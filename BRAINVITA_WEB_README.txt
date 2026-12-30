BRAINVITA — LOCAL WEB APPLICATION
=================================
Research demonstration only. Not a medical diagnostic application.
This package wraps the existing verified brainvita_backend.py without changing
the model, preprocessing, calibration, thresholds, or dataset.

INSTALL
1. Copy brainvita_web_app.zip to ~/brainvita (the Ubuntu/WSL project folder).
2. Activate the project's existing .venv. From ~/brainvita run:
      python -m zipfile -e brainvita_web_app.zip .
3. Check the new files:
      ls -lh brainvita_web.py test_brainvita_web.py brainvita_web/
4. Run the web transport self-test:
      python -u brainvita_web.py --self-test
   This uses only a synthetic fixed test engine and a temporary test database.
   It does not load TensorFlow, make real predictions, or read your dataset.
5. Start the REAL application:
      python -u brainvita_web.py 2>&1 | tee brainvita_web.log
   Wait for "BrainVita is ready: http://127.0.0.1:8765/".
6. Open http://127.0.0.1:8765/ in your Windows browser on the same computer.
   Keep the Ubuntu terminal running. Ctrl+C stops the application.
   If port 8765 is occupied, use --port 8766 and open the corresponding URL.
   If WSL localhost forwarding is unavailable, troubleshoot WSL networking;
   do not bind the research application to a public interface.

APP INTEGRATION CHECK (VALIDATION IMAGES ONLY)
- Home loads; engine shows "Engine verified".
- New scan: Scan and Save are disabled before upload.
- Select an image from reconstructed_dataset/Validation, not Testing.
  Use JPEG/PNG, 8-bit grayscale/RGB, no alpha, <=16 MiB, 32–4096 px per side
  and <=16 million pixels. Input format checks cannot certify MRI modality
  or clinical suitability.
- Run scan with visual attribution enabled. Confirm locked binary-first
  decision, calibrated tumor score, class probability bars, and preview/maps.
- Repeat with attribution disabled; confirm identical prediction/score to
  display precision and no Grad-CAM maps. Compare against backend verification.
- Save with a pseudonymous case label, e.g. Demo-001. Verify auto ID in Records.
- Reload the page, confirm the record persists, and delete the demo record.
- Try an invalid or unsupported file; verify no valid result can be saved.
- Test at narrow browser width. Clipboard pasting is subject to browser
  support and the same input validation (e.g., alpha PNGs may be rejected).

LOCAL STORAGE
Only case label, automatic ID, UTC timestamp, decision, predicted class,
calibrated tumor score, model name and configuration SHA are written to:
  results/app_records/records.sqlite3
Images and Grad-CAM maps are not saved by the web app. A bounded in-memory
cache holds only result metadata for up to 30 minutes before explicit save.
Browser previews and responses are transient; this is not a privacy-secure
medical records system. SQLite is not encrypted. Do not upload identifiable
patient data or use real patient names. Keep the server local and do not
expose it publicly. Deletion removes the row but is not secure erasure.

LIMITATIONS
The shown scores are image-level model estimates, not patient-level risk.
The model does not classify benign vs malignant tumors and cannot rule out
disease. Grad-CAM is coarse positive model attribution, not segmentation,
clinical localization or proof. The internal held-out evaluation is not
external/clinical validation. No further tuning using held-out test results.

PACKAGE CONTENTS
brainvita_web.py
test_brainvita_web.py
brainvita_web/index.html
brainvita_web/style.css
brainvita_web/app.js
BRAINVITA_WEB_README.txt

The server uses Python standard-library modules. Run inside the existing
verified TensorFlow/OpenCV/GPU environment; no new framework is required.
The synthetic API tests and code syntax checks passed in the build environment.
Live browser rendering and actual locked-GPU inference through the website
still need verification on the target laptop.
