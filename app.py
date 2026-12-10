import os, io, json, time, uuid, shutil, zipfile, threading, pickle
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string, redirect, url_for, session, send_from_directory, abort
from werkzeug.utils import secure_filename
from deepface import DeepFace

# FaceFind: single-file Flask app. Default admin: admin / admin123.
# Set ADMIN_USERNAME, ADMIN_PASSWORD, SECRET_KEY and DATA_DIR in production.
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-key-before-production")
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "700")) * 1024 * 1024
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "0") == "1")

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")
DATA_DIR = Path(os.environ.get("DATA_DIR", "./facefind_data")).resolve()
DATASET_DIR, UPLOAD_DIR = DATA_DIR / "dataset", DATA_DIR / "uploads"
CACHE_FILE = DATA_DIR / "face_index.pkl"
for d in (DATA_DIR, DATASET_DIR, UPLOAD_DIR): d.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_ZIP_FILES = int(os.environ.get("MAX_ZIP_FILES", "30000"))
MAX_UNZIPPED_BYTES = int(os.environ.get("MAX_UNZIPPED_GB", "4")) * 1024**3
MODEL_NAME = os.environ.get("FACE_MODEL", "Facenet512")
DETECTOR_BACKEND = os.environ.get("FACE_DETECTOR", "opencv")
FACE_DISTANCE_THRESHOLD = float(os.environ.get("FACE_DISTANCE_THRESHOLD", "0.30"))

state_lock = threading.RLock()
model_lock = threading.Lock()
index_lock = threading.RLock()
face_index = []
index_state = {"status":"empty","message":"No image dataset has been uploaded yet.","progress":0,
               "processed":0,"total":0,"faces":0,"images":0,"started_at":None,"finished_at":None,"error":None}

def update_state(**kwargs):
    with state_lock:
        index_state.update(kwargs)
        return dict(index_state)

def admin_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"): return redirect(url_for("admin_login", next=request.path))
        return fn(*args, **kwargs)
    return wrapped

def count_images():
    return sum(1 for p in DATASET_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

def restore_cache():
    global face_index
    if not CACHE_FILE.exists(): return False
    try:
        with CACHE_FILE.open("rb") as f: cached = pickle.load(f)
        if not isinstance(cached, list):
            raise ValueError("Saved face index has an invalid format.")
        face_index = cached
        update_state(status="ready",message=f"Saved index restored: {len(cached)} faces searchable.",
                     progress=100,faces=len(cached),images=count_images(),error=None)
        return True
    except Exception:
        app.logger.exception("Could not restore face index")
        return False

def restore_or_start_indexing():
    if restore_cache(): return
    total = count_images()
    if not total: return
    update_state(status="queued",message="Recovering the saved dataset after a service restart...",
                 progress=0,processed=0,total=total,faces=0,images=total,error=None)
    if not start_indexing():
        app.logger.error("Could not resume indexing for the saved dataset.")

def save_cache(entries):
    temp = CACHE_FILE.with_suffix(".tmp")
    with temp.open("wb") as f: pickle.dump(entries, f, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(CACHE_FILE)

def extract_zip_safely(zip_path):
    staging = DATA_DIR / ("dataset_staging_" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=True)
    total_bytes, accepted = 0, 0
    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = archive.infolist()
            if len(members) > MAX_ZIP_FILES: raise ValueError(f"ZIP contains too many entries (limit {MAX_ZIP_FILES}).")
            for member in members:
                if member.is_dir(): continue
                total_bytes += member.file_size
                if total_bytes > MAX_UNZIPPED_BYTES: raise ValueError("ZIP exceeds the uncompressed-size limit.")
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts: raise ValueError("ZIP contains an unsafe path.")
                if rel.suffix.lower() not in IMAGE_EXTENSIONS: continue
                target = (staging / rel).resolve()
                if staging.resolve() not in target.parents: raise ValueError("ZIP contains an unsafe path.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("wb") as dst: shutil.copyfileobj(src, dst)
                accepted += 1
        if not accepted: raise ValueError("No JPG, JPEG, PNG, WEBP or BMP images were found.")
        old = DATA_DIR / ("dataset_old_" + uuid.uuid4().hex)
        if DATASET_DIR.exists(): DATASET_DIR.rename(old)
        staging.rename(DATASET_DIR)
        shutil.rmtree(old, ignore_errors=True)
        return accepted
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

def representations(image):
    # One shared model instance; serialised calls keep memory use predictable.
    with model_lock:
        reps = DeepFace.represent(img_path=image, model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND, enforce_detection=True,
            align=True, normalization="Facenet2018")
    if isinstance(reps, dict): reps = [reps]
    out = []
    for rep in reps:
        area = rep.get("facial_area") or {}
        out.append({"embedding":np.asarray(rep["embedding"],dtype=np.float32),
                    "area":max(1,int(area.get("w",1))*int(area.get("h",1)))})
    return out

def index_dataset():
    global face_index
    try:
        paths = [p for p in DATASET_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        total = len(paths)
        if not total: raise ValueError("No supported images to index.")
        update_state(status="indexing",message="Loading face model and preparing index...",
                     progress=0,processed=0,total=total,faces=0,images=total,
                     started_at=time.time(),finished_at=None,error=None)
        new_index = []
        for i, path in enumerate(paths, 1):
            try:
                img = cv2.imread(str(path))
                if img is not None:
                    # Downscale oversized photos for faster face detection.
                    # This preserves enough detail for ordinary face matching.
                    height, width = img.shape[:2]
                    longest = max(height, width)
                    if longest > 1280:
                        scale = 1280.0 / longest
                        img = cv2.resize(img, (int(width * scale), int(height * scale)),
                                         interpolation=cv2.INTER_AREA)
                    for face in representations(img):
                        new_index.append({"relative_path":path.relative_to(DATASET_DIR).as_posix(),
                                          "embedding":face["embedding"],"area":face["area"]})
            except Exception as exc:
                app.logger.info("Skipping %s: %s", path.name, exc)
            update_state(status="indexing",message=f"Analysed {i:,}/{total:,} images · {len(new_index):,} faces found",
                         progress=int(i*100/total),processed=i,total=total,faces=len(new_index),images=total)
        save_cache(new_index)
        with index_lock: face_index = new_index
        update_state(status="ready",message=f"Index complete: {total:,} images analysed, {len(new_index):,} faces detected.",
                     progress=100,processed=total,total=total,faces=len(new_index),images=total,
                     finished_at=time.time(),error=None)
    except Exception as exc:
        app.logger.exception("Indexing failed")
        update_state(status="error",message=f"Indexing failed: {exc}",error=str(exc),finished_at=time.time())

def cosine_distance(a,b):
    a,b=np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return 1.0 if den == 0 else float(1.0-np.dot(a,b)/den)

def start_indexing():
    with state_lock:
        if index_state["status"] == "indexing": return False
        threading.Thread(target=index_dataset,daemon=True,name="face-indexer").start()
        return True

STYLE = r"""
<style>
:root{--bg:#0b1020;--panel:#141e33;--line:#2b3a59;--txt:#eef3ff;--muted:#9cabc8;--purple:#8878ff;--cyan:#54d8cf}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 85% 0,#24254c 0,transparent 35%),var(--bg);color:var(--txt);font:15px Inter,system-ui,Arial}
.shell{max-width:1160px;margin:auto;padding:26px 20px 60px}.nav{display:flex;justify-content:space-between;align-items:center;gap:14px;margin-bottom:36px}.logo{font-size:22px;font-weight:850;color:var(--txt);text-decoration:none}.logo span{color:var(--cyan)}.tag{border:1px solid var(--line);padding:8px 12px;border-radius:30px;color:var(--muted);font-size:12px}
h1{font-size:clamp(34px,5vw,54px);line-height:1.05;letter-spacing:-1.8px;margin:12px 0}.eyebrow{color:var(--cyan);font-size:11px;font-weight:800;letter-spacing:2px;text-transform:uppercase}.lead,.muted{color:var(--muted);line-height:1.65}.lead{max-width:720px}.muted{font-size:13px}
.panel{background:linear-gradient(145deg,#17223a,#111a2d);border:1px solid var(--line);border-radius:18px;padding:22px;min-width:0}.panel h2{font-size:18px;margin:0 0 8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.btn{display:inline-flex;align-items:center;justify-content:center;border:0;border-radius:10px;padding:11px 16px;background:linear-gradient(110deg,var(--purple),#625ce9);color:white;font-weight:750;cursor:pointer;text-decoration:none;font-size:14px}.btn.alt{background:#263654;border:1px solid #3b4d70}.btn.danger{background:#542b3a;border:1px solid #814355}.btn:disabled{opacity:.45;cursor:not-allowed}
input[type=text],input[type=password]{width:100%;padding:12px;margin-top:7px;border-radius:10px;background:#0d1628;border:1px solid var(--line);color:var(--txt)}input[type=file]{max-width:100%;color:var(--muted)}.field{margin:15px 0}.field label{font-size:13px;font-weight:650}
.drop{padding:22px;border:1px dashed #526384;border-radius:13px;background:#0d1628;text-align:center;margin-top:14px}.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}.status{padding:13px 15px;border:1px solid var(--line);border-radius:12px;background:#0d1628;color:var(--muted);font-size:13px;line-height:1.55;margin-top:15px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}.stat{padding:15px;border:1px solid var(--line);border-radius:13px;background:var(--panel)}.stat b{font-size:24px;display:block}.stat span{font-size:12px;color:var(--muted)}
.bar{height:9px;background:#26334d;border-radius:10px;overflow:hidden;margin-top:12px}.bar div{height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s}
.camera{background:#0d1628;padding:12px;border-radius:13px;margin-top:12px}video,#preview{width:100%;max-height:330px;object-fit:cover;background:#050912;border-radius:10px;display:none}#preview{object-fit:contain}.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:14px;margin-top:15px}.photo{border:1px solid var(--line);background:var(--panel);border-radius:13px;overflow:hidden}.photo img{width:100%;height:175px;object-fit:cover;display:block}.meta{padding:11px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}.score{color:var(--cyan);font-weight:800}.empty{text-align:center;padding:35px;border:1px dashed var(--line);border-radius:14px;color:var(--muted);margin-top:15px}.alert{border:1px solid #704354;background:#321e2b;color:#ffd5dc;border-radius:11px;padding:12px;margin-bottom:15px}footer{margin-top:32px;color:#8492ad;font-size:12px;line-height:1.6}
@media(max-width:760px){.grid{grid-template-columns:1fr}.shell{padding:20px 14px 45px}.stats{grid-template-columns:1fr 1fr}.nav{align-items:flex-start}}
</style>
"""

CLIENT_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FaceFind</title>""" + STYLE + r"""</head><body><main class="shell">
<header class="nav"><a class="logo" href="/">✳ Face<span>Find</span></a><span class="tag">AI PHOTO SEARCH</span></header>
<div class="eyebrow">Find yourself in the collection</div><h1>Your photos.<br>Found in seconds.</h1><p class="lead">Scan your face or upload a selfie. FaceFind searches the admin's photo collection and displays photographs containing a similar face. No client account is needed.</p>
<div class="stats"><div class="stat"><b id="images">—</b><span>Photos in collection</span></div><div class="stat"><b id="faces">—</b><span>Faces indexed</span></div><div class="stat"><b id="state">—</b><span>Search availability</span></div></div>
<section class="panel"><h2>Scan your face</h2><p class="muted">Use a well-lit, front-facing image with one clearly visible face.</p><div class="grid">
<div><div class="camera"><video id="video" autoplay playsinline muted></video><canvas id="canvas" hidden></canvas><img id="preview"><div id="placeholder" class="empty" style="margin:0">Camera preview will appear here</div></div>
<div class="actions"><button class="btn alt" onclick="startCam()">Start camera</button><button class="btn alt" onclick="capture()">Capture</button><label class="btn alt">Upload selfie<input id="selfie" type="file" accept="image/*" hidden onchange="chooseSelfie(event)"></label></div></div>
<div><div class="status" id="message">Checking photo collection...</div><div class="actions"><button class="btn" id="search" onclick="searchPhotos()" disabled>Find my photos</button></div><p class="muted">The selfie is used for this search and is not added to the dataset.</p></div>
</div></section>
<div style="display:flex;justify-content:space-between;align-items:center;margin-top:30px"><h2>Matching photographs</h2><span class="tag" id="total">0 results</span></div><div id="results" class="empty">Your matching photographs will appear here.</div>
<footer>Use this service only with permission to process the photographs and facial data. Face recognition can make mistakes and is not proof of identity.</footer></main>
<script>
const $=id=>document.getElementById(id);let stream=null,blob=null;
async function status(){try{let d=await(await fetch('/api/status')).json();$('images').textContent=d.images;$('faces').textContent=d.faces;$('state').textContent=d.ready?'Ready':d.status==='indexing'?'Preparing':'Unavailable';$('search').disabled=!d.ready;$('message').textContent=d.ready?'Collection is ready. Scan your face or upload a selfie.':d.message}catch(e){$('message').textContent='Could not check collection status.'}}
async function startCam(){try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});$('video').srcObject=stream;$('video').style.display='block';$('preview').style.display='none';$('placeholder').style.display='none';blob=null}catch(e){$('message').textContent='Camera unavailable. Allow camera access or upload a selfie.'}}
function capture(){let v=$('video');if(!stream||!v.videoWidth){$('message').textContent='Start the camera first.';return}let c=$('canvas');c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);c.toBlob(b=>{blob=b;$('preview').src=URL.createObjectURL(b);$('preview').style.display='block';$('video').style.display='none';$('placeholder').style.display='none';$('message').textContent='Face captured. Click Find my photos.'},'image/jpeg',.92)}
function chooseSelfie(e){let f=e.target.files[0];if(!f)return;if(!f.type.startsWith('image/'))return;$('video').style.display='none';$('placeholder').style.display='none';$('preview').src=URL.createObjectURL(f);$('preview').style.display='block';blob=f;$('message').textContent='Selfie selected. Click Find my photos.'}
async function searchPhotos(){if(!blob){$('message').textContent='Capture a face or upload a selfie first.';return}$('search').disabled=true;$('message').textContent='Analysing face and searching...';$('results').className='empty';$('results').textContent='Searching...';let fd=new FormData();fd.append('face',blob,'selfie.jpg');try{let r=await fetch('/api/search',{method:'POST',body:fd}),d=await r.json();if(!r.ok)throw Error(d.message);$('message').textContent=d.message;$('total').textContent=d.matches.length+' results';if(!d.matches.length){$('results').className='empty';$('results').textContent='No matching photographs found. Try a clearer selfie.'}else{$('results').className='gallery';$('results').innerHTML=d.matches.map(x=>`<article class="photo"><img loading="lazy" src="${x.url}" alt="Matched photo"><div class="meta"><div class="score">${x.similarity}% similarity score</div><div>${esc(x.name)}</div></div></article>`).join('')}}catch(e){$('message').textContent=e.message;$('results').className='empty';$('results').textContent='Search could not be completed.'}finally{$('search').disabled=false}}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
status();setInterval(status,15000);
</script></body></html>"""

LOGIN_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Admin login</title>""" + STYLE + r"""</head><body><main class="shell" style="max-width:520px"><header class="nav"><a class="logo" href="/">✳ Face<span>Find</span></a><span class="tag">ADMIN ACCESS</span></header><section class="panel"><div class="eyebrow">Restricted area</div><h1 style="font-size:36px">Admin login</h1><p class="muted">Sign in to upload and manage the photo collection.</p>{% if error %}<div class="alert">{{error}}</div>{% endif %}<form method="post"><div class="field"><label>Username</label><input name="username" type="text" autocomplete="username" required></div><div class="field"><label>Password</label><input name="password" type="password" autocomplete="current-password" required></div><button class="btn" style="width:100%">Sign in</button></form></section></main></body></html>"""

ADMIN_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FaceFind Admin</title>""" + STYLE + r"""</head><body><main class="shell">
<header class="nav"><a class="logo" href="/">✳ Face<span>Find</span></a><div style="display:flex;gap:9px;flex-wrap:wrap"><span class="tag">ADMIN DASHBOARD</span><a class="btn alt" href="/admin/logout">Log out</a></div></header>
<div class="eyebrow">Collection management</div><h1 style="font-size:42px">Admin dashboard</h1><p class="lead">Upload a ZIP image collection, monitor background indexing and manage the searchable dataset. Clients do not need accounts.</p>
<div class="stats"><div class="stat"><b id="images">0</b><span>Images uploaded</span></div><div class="stat"><b id="faces">0</b><span>Faces indexed</span></div><div class="stat"><b id="state">—</b><span>Index status</span></div></div>
<div class="grid"><section class="panel"><h2>Upload image dataset</h2><p class="muted">ZIP supports nested folders. Accepted formats: JPG, JPEG, PNG, WEBP and BMP. A new ZIP replaces the existing collection after successful extraction.</p><form id="form"><div class="drop">📦 Choose dataset ZIP<br><input id="zip" type="file" accept=".zip" required></div><div class="actions"><button class="btn" id="upload">Upload &amp; start indexing</button></div></form><div class="status" id="uploadMsg">Choose a ZIP file to start.</div></section>
<section class="panel"><h2>Indexing progress</h2><p class="muted">Analysis runs in the background. Progress updates automatically.</p><div class="bar"><div id="bar"></div></div><div class="status" id="progress">Waiting for dataset...</div><div class="actions"><button class="btn alt" onclick="refresh()">Refresh status</button><a class="btn alt" href="/" target="_blank">Open client website</a></div></section></div>
<section class="panel" style="margin-top:18px"><h2>Dataset controls</h2><p class="muted">Delete all dataset images and saved face embeddings. This cannot be undone.</p><button class="btn danger" id="del" onclick="deleteData()">Delete dataset</button><div class="status" id="note">Admin-only controls.</div></section>
<footer>Change the default admin password using ADMIN_PASSWORD before public deployment. Configure a persistent Render disk to preserve the dataset and face index.</footer></main>
<script>
const $=id=>document.getElementById(id);
async function refresh(){try{let d=await(await fetch('/admin/api/status')).json();$('images').textContent=d.images;$('faces').textContent=d.faces;$('state').textContent=d.status;$('bar').style.width=(d.progress||0)+'%';$('progress').textContent=d.message+(d.error?' Error: '+d.error:'')}catch(e){$('progress').textContent='Could not load status.'}}
$('form').addEventListener('submit',async e=>{e.preventDefault();let f=$('zip').files[0];if(!f)return;let fd=new FormData();fd.append('dataset',f);$('upload').disabled=true;$('uploadMsg').textContent='Uploading ZIP. Please wait for upload to finish...';try{let r=await fetch('/admin/dataset',{method:'POST',body:fd}),d=await r.json();if(!r.ok)throw Error(d.message);$('uploadMsg').textContent=d.message;refresh()}catch(e){$('uploadMsg').textContent=e.message}finally{$('upload').disabled=false}});
async function deleteData(){if(!confirm('Delete the complete dataset and index?'))return;$('del').disabled=true;try{let r=await fetch('/admin/dataset',{method:'DELETE'}),d=await r.json();$('note').textContent=d.message;refresh()}catch(e){$('note').textContent='Delete failed.'}finally{$('del').disabled=false}}
refresh();setInterval(refresh,2000);
</script></body></html>"""

@app.get("/")
def home(): return render_template_string(CLIENT_HTML)

@app.route("/admin/login", methods=["GET","POST"])
def admin_login():
    if request.method == "POST":
        if request.form.get("username") == ADMIN_USERNAME and request.form.get("password") == ADMIN_PASSWORD:
            session.clear(); session["is_admin"] = True
            return redirect(url_for("admin"))
        return render_template_string(LOGIN_HTML,error="Incorrect username or password.")
    if session.get("is_admin"): return redirect(url_for("admin"))
    return render_template_string(LOGIN_HTML,error=None)

@app.get("/admin/logout")
def admin_logout(): session.clear(); return redirect(url_for("admin_login"))

@app.get("/admin")
@admin_required
def admin(): return render_template_string(ADMIN_HTML)

@app.get("/api/status")
def public_status():
    with state_lock:
        return jsonify(ready=index_state["status"]=="ready" and len(face_index)>0,
                       status=index_state["status"],message=index_state["message"],
                       images=index_state["images"],faces=index_state["faces"])

@app.get("/admin/api/status")
@admin_required
def admin_status():
    with state_lock: return jsonify(dict(index_state))

@app.post("/admin/dataset")
@admin_required
def upload_dataset():
    global face_index
    with state_lock:
        if index_state["status"] in ("indexing","extracting"):
            return jsonify(message="A dataset upload or indexing task is already running."),409
    file=request.files.get("dataset")
    if not file or not file.filename.lower().endswith(".zip"):
        return jsonify(message="Please choose a valid ZIP file."),400
    zip_path=UPLOAD_DIR/(uuid.uuid4().hex+"_"+secure_filename(file.filename))
    file.save(zip_path)
    try:
        update_state(status="extracting",message="Extracting ZIP safely...",progress=0,error=None)
        number=extract_zip_safely(zip_path)
        with index_lock: face_index=[]
        CACHE_FILE.unlink(missing_ok=True)
        update_state(status="queued",message=f"{number:,} images extracted. Background indexing is starting.",
                     progress=0,processed=0,total=number,faces=0,images=number,error=None)
        if not start_indexing(): return jsonify(message="Another indexing task is active."),409
        return jsonify(message=f"Upload complete. {number:,} images queued for background indexing.")
    except zipfile.BadZipFile:
        update_state(status="error",message="Invalid ZIP archive.",error="Invalid ZIP archive.")
        return jsonify(message="The uploaded file is not a valid ZIP archive."),400
    except Exception as exc:
        app.logger.exception("Dataset upload failed")
        update_state(status="error",message=f"Could not process ZIP: {exc}",error=str(exc))
        return jsonify(message=f"Could not process ZIP: {exc}"),400
    finally:
        zip_path.unlink(missing_ok=True)

@app.delete("/admin/dataset")
@admin_required
def delete_dataset():
    global face_index
    with state_lock:
        if index_state["status"] in ("indexing","extracting"):
            return jsonify(message="Wait for the current task to finish before deleting."),409
    shutil.rmtree(DATASET_DIR,ignore_errors=True); DATASET_DIR.mkdir(parents=True,exist_ok=True)
    CACHE_FILE.unlink(missing_ok=True)
    with index_lock: face_index=[]
    update_state(status="empty",message="Dataset deleted. Upload a new ZIP to begin.",
                 progress=0,processed=0,total=0,faces=0,images=0,
                 started_at=None,finished_at=None,error=None)
    return jsonify(message="Dataset and saved face index deleted.")

@app.post("/api/search")
def search():
    with state_lock:
        if index_state["status"]!="ready":
            return jsonify(message="The photo collection is not ready yet. Please try again shortly."),503
    file=request.files.get("face")
    if not file: return jsonify(message="Capture or upload a selfie first."),400
    raw=np.frombuffer(file.read(),dtype=np.uint8); image=cv2.imdecode(raw,cv2.IMREAD_COLOR)
    if image is None: return jsonify(message="The selected image could not be read."),400
    try:
        queries=representations(image)
        if not queries: return jsonify(message="No face detected. Use a clear, front-facing selfie."),400
        query=max(queries,key=lambda x:x["area"])["embedding"]
        best={}
        with index_lock: entries=list(face_index)
        for entry in entries:
            dist=cosine_distance(query,entry["embedding"]); name=entry["relative_path"]
            if dist<=FACE_DISTANCE_THRESHOLD and (name not in best or dist<best[name]): best[name]=dist
        matches=[]
        for name,dist in best.items():
            matches.append({"name":name,"url":url_for("photo",filename=name),
                            "similarity":round(max(0,min(100,(1-dist)*100)),1)})
        matches.sort(key=lambda x:x["similarity"],reverse=True)
        return jsonify(matches=matches,message=f"Search complete. Found {len(matches)} matching photograph(s).")
    except ValueError:
        return jsonify(message="No face detected. Try a clearer image with one visible face."),400
    except Exception as exc:
        app.logger.exception("Face search failed")
        return jsonify(message=f"Face search failed: {exc}"),500

@app.get("/photo/<path:filename>")
def photo(filename):
    candidate=(DATASET_DIR/filename).resolve()
    if DATASET_DIR.resolve() not in candidate.parents or not candidate.is_file(): abort(404)
    return send_from_directory(DATASET_DIR,filename)

@app.errorhandler(413)
def too_large(_): return jsonify(message="Upload too large. Increase MAX_UPLOAD_MB if required."),413

try: restore_or_start_indexing()
except Exception: app.logger.exception("Startup cache restore failed")

if __name__=="__main__":
    app.run(host="0.0.0.0",port=int(os.environ.get("PORT","10000")),debug=False,threaded=True)
