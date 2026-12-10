# FaceFind

FaceFind is a Flask app that indexes an image collection and lets visitors search it with a selfie. Use it only with permission to process the photographs and facial data.

## Deploy on Render

1. Push this repository to GitHub and create a new Render Blueprint from it.
2. Set a strong `ADMIN_PASSWORD` when prompted. The Blueprint generates a unique `SECRET_KEY` and configures secure cookies.
3. Deploy the service. It uses Python 3.11, Gunicorn, a Standard web instance, and a 10 GB persistent disk mounted at `/var/data`.
4. Open `/admin/login`, sign in as `admin` (or your configured `ADMIN_USERNAME`), and upload a ZIP image collection.

The persistent disk keeps uploaded images and the face index across deploys. If a restart interrupts indexing or the saved face index is unreadable, the app rebuilds it from the persisted images on startup. The disk requires a paid Render instance; do not remove it or change `DATA_DIR` to the ephemeral service filesystem if you need to preserve data. The single Gunicorn worker is intentional: indexing status and the face index are held in process memory. To increase capacity, use a shared database/cache design before adding workers or instances. The Standard plan is recommended for the TensorFlow face model; larger collections may require more disk or memory.

## Run locally

1. Use Python 3.11 and create/activate a virtual environment.
2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Set a unique `SECRET_KEY` and a strong `ADMIN_PASSWORD` before starting the app. For example, in PowerShell:

   ```powershell
   $env:SECRET_KEY = "<a long random value>"
   $env:ADMIN_PASSWORD = "<a strong password>"
   python app.py
   ```

4. Open `http://localhost:10000/admin/login`, sign in with `ADMIN_USERNAME` (default `admin`) and the `ADMIN_PASSWORD` you set, then upload a ZIP of images.

The app's built-in fallback credentials are `admin` / `admin123`, and its fallback session key is not secure. Never expose a locally run instance publicly without setting `SECRET_KEY` and `ADMIN_PASSWORD`. Use HTTPS and set `COOKIE_SECURE=1` in production.

## Configuration

The app reads these optional environment variables:

| Variable | Purpose | Default |
| --- | --- | --- |
| `SECRET_KEY` | Flask session signing key | Insecure development fallback |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Admin login | `admin` / `admin123` |
| `DATA_DIR` | Dataset, uploads, and face-index storage | `./facefind_data` (Render: `/var/data/facefind_data`) |
| `PORT` | Web server port | `10000` |
| `COOKIE_SECURE` | Set secure session cookies when set to `1` | `0` |
| `MAX_UPLOAD_MB` | Maximum request size in MB | `700` |
| `MAX_ZIP_FILES` | Maximum ZIP entries | `30000` |
| `MAX_UNZIPPED_GB` | Maximum extracted ZIP size in GB | `4` |
| `FACE_MODEL` | DeepFace model name | `Facenet512` |
| `FACE_DETECTOR` | DeepFace detector backend | `opencv` |
| `FACE_DISTANCE_THRESHOLD` | Maximum cosine distance for a match | `0.30` |

## Data and privacy

The local `facefind_data/` directory can contain personal photographs, uploaded archives, and biometric face embeddings. It is intentionally excluded from Git. Provide the dataset separately in a secure, access-controlled storage location; do not commit it to this repository.
