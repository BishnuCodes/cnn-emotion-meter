"""
=====================================================================
  HAPPINESS / SADNESS METER  -  Real-Time Facial Emotion Recognition
  Computer Vision Project  |  SHARMA SUTIHAR BISHNU KUMAR (2024-791041)
=====================================================================
Needs only:  pip install opencv-python numpy
Model file:  models/emotion_model.onnx   (CNN trained on FER-2013: happy / neutral / sad)

Run (from the project folder):
    python app/emotion_app.py                 -> live webcam demo (camera 0, falls back to 1)
    python app/emotion_app.py --camera 0      -> choose a different camera
    python app/emotion_app.py --image a.jpg   -> analyse one photo

Keys in the window:
    Q = quit      S = save screenshot     C = switch camera
    R = show training results (graphs + report)
    E = evaluate the model on the FER-2013 test set (accuracy + confusion matrix)
    H = show / hide help
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

# ------------------------------------------------------------------ settings
MODEL_PATH = "models/emotion_model.onnx"
TEST_DIR = "fer2013/test"                 # FER-2013 test folder (for the E key)
RESULTS_DIR = "results/C_final"          # training_curves.png, confusion_matrix.png, test_report.txt
CLASSES = ["happy", "neutral", "sad"]
IMG = 48

# mood score thresholds:  score = (P(happy) - P(sad)) * 100   ->  -100 ... +100
LEVELS = [  # (min score, label, colour BGR)
    (80,   "Totally Happy",  (0, 200, 0)),
    (50,   "Very Happy",     (0, 220, 120)),
    (20,   "Slightly Happy", (0, 220, 220)),
    (-20,  "Neutral",        (200, 200, 200)),
    (-50,  "Slightly Sad",   (0, 165, 255)),
    (-80,  "Very Sad",       (0, 90, 255)),
    (-101, "Totally Sad",    (0, 0, 255)),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ------------------------------------------------------------------ model
class EmotionModel:
    """Runs the ONNX CNN with OpenCV's DNN module (no TensorFlow needed)."""

    def __init__(self, path):
        if not os.path.exists(path):
            raise SystemExit(f"Model not found: {path}\nPut emotion_model.onnx in the 'models' folder.")
        self.net = cv2.dnn.readNetFromONNX(path)

    def predict(self, faces48):
        """faces48: array (N, 48, 48) of grey faces 0-255 -> probabilities (N, 3)."""
        x = np.asarray(faces48, np.float32).reshape(-1, IMG, IMG, 1)
        self.net.setInput(x)
        return self.net.forward().reshape(len(x), len(CLASSES))


def mood_from_probs(p):
    p_happy, p_neutral, p_sad = [float(v) for v in p]
    score = (p_happy - p_sad) * 100
    for threshold, label, colour in LEVELS:
        if score >= threshold:
            break
    percent = p_neutral * 100 if label == "Neutral" else abs(score)
    return dict(score=score, label=label, colour=colour, percent=percent,
                happy=p_happy * 100, neutral=p_neutral * 100, sad=p_sad * 100)


# ------------------------------------------------------------------ drawing
def draw_emoji(img, center, r, score):
    """Emoji whose mouth bends with the mood score; tear when very sad."""
    cx, cy = center
    curve = float(np.clip(score / 100.0, -1, 1))
    cv2.circle(img, (cx, cy), r, (0, 215, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), r, (0, 140, 200), max(2, r // 25), cv2.LINE_AA)
    eye_dx, eye_y = int(r * 0.35), cy - int(r * 0.25)
    eye_h = int(r * 0.16 * (1 - 0.5 * max(curve, 0)))
    for ex in (cx - eye_dx, cx + eye_dx):
        cv2.ellipse(img, (ex, eye_y), (int(r * 0.09), max(eye_h, 2)), 0, 0, 360, (40, 40, 40), -1, cv2.LINE_AA)
    if curve < -0.2:   # sad eyebrows
        tilt = int(r * 0.15 * -curve)
        for side in (-1, 1):
            cv2.line(img, (cx + side * int(r * 0.20), eye_y - int(r * 0.25) - tilt),
                     (cx + side * int(r * 0.50), eye_y - int(r * 0.25) + tilt // 2),
                     (40, 40, 40), max(2, r // 18), cv2.LINE_AA)
    w, base_y = r * 0.5, cy + r * 0.38
    pts = [[int(cx + x), int(base_y + curve * r * 0.28 * (1 - (x / w) ** 2) - curve * r * 0.10)]
           for x in np.linspace(-w, w, 30)]
    cv2.polylines(img, [np.array(pts, np.int32)], False, (40, 40, 40), max(2, r // 12), cv2.LINE_AA)
    if curve < -0.5:   # tear
        tx, ty = cx + eye_dx, eye_y + int(r * 0.25)
        cv2.circle(img, (tx, ty + int(r * 0.08)), int(r * 0.08), (255, 160, 60), -1, cv2.LINE_AA)
        tri = np.array([[tx - int(r * .075), ty + int(r * .06)], [tx + int(r * .075), ty + int(r * .06)],
                        [tx, ty - int(r * .08)]], np.int32)
        cv2.fillPoly(img, [tri], (255, 160, 60), cv2.LINE_AA)


def draw_bar(img, x, y, w, h, value, colour, text):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * value / 100), y + h), colour, -1)
    cv2.putText(img, text, (x + 5, y + h - 5), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"{value:.1f}%", (x + w - 60, y + h - 5), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def put_box_text(img, lines, x, y, scale=0.55, colour=(255, 255, 255)):
    """Text lines on a dark semi-transparent box."""
    h = int(26 * scale / 0.55)
    wmax = max(cv2.getTextSize(l, FONT, scale, 1)[0][0] for l in lines) + 20
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + wmax, y + h * len(lines) + 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (x + 10, y + h * (i + 1)), FONT, scale, colour, 1, cv2.LINE_AA)


# ------------------------------------------------------------------ face analysis
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if cascade.empty():
    raise SystemExit("Face detector not found. Run:  pip install --upgrade \"opencv-python<5\"")


def analyse_frame(frame, model, smooth=None, alpha=0.4):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(80, 80))
    if len(faces) == 0:
        return frame, []
    crops = [cv2.resize(gray[y:y + h, x:x + w], (IMG, IMG)) for (x, y, w, h) in faces]
    probs_all = model.predict(np.stack(crops))
    results = []
    for i, ((x, y, w, h), probs) in enumerate(zip(faces, probs_all)):
        if smooth is not None:                      # smooth between frames -> no flicker
            probs = alpha * probs + (1 - alpha) * smooth.get(i, probs)
            smooth[i] = probs
        m = mood_from_probs(probs)
        results.append(m)
        cv2.rectangle(frame, (x, y), (x + w, y + h), m["colour"], 2)
        cv2.putText(frame, f"{m['label']}  {m['percent']:.0f}%", (x, max(25, y - 12)),
                    FONT, 0.8, m["colour"], 2, cv2.LINE_AA)
        r = max(28, w // 5)
        draw_emoji(frame, (min(frame.shape[1] - r - 5, x + w + r + 10), y + r), r, m["score"])
        bx, by, bw = x, min(frame.shape[0] - 70, y + h + 8), max(w, 180)
        draw_bar(frame, bx, by, bw, 20, m["happy"], (0, 180, 0), "Happy")
        draw_bar(frame, bx, by + 23, bw, 20, m["neutral"], (130, 130, 130), "Neutral")
        draw_bar(frame, bx, by + 46, bw, 20, m["sad"], (200, 80, 0), "Sad")
    return frame, results


# ------------------------------------------------------------------ results screens
def results_screen():
    """Training graphs + confusion matrix + report, combined in one image."""
    canvas = np.full((760, 1300, 3), 255, np.uint8)
    cv2.putText(canvas, "Training Results (FER-2013: happy / neutral / sad)", (20, 40), FONT, 1.0, (90, 40, 0), 2, cv2.LINE_AA)
    curves = cv2.imread(os.path.join(RESULTS_DIR, "training_curves.png"))
    cm = cv2.imread(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    if curves is not None:
        curves = cv2.resize(curves, (1260, int(1260 * curves.shape[0] / curves.shape[1])))
        ch = min(curves.shape[0], 420)
        canvas[60:60 + ch, 20:1280] = curves[:ch]
    else:
        cv2.putText(canvas, "results/training_curves.png not found", (30, 120), FONT, 0.7, (0, 0, 255), 2)
    y0 = 490
    if cm is not None:
        cm = cv2.resize(cm, (int(260 * cm.shape[1] / cm.shape[0]), 260))
        canvas[y0:y0 + cm.shape[0], 20:20 + cm.shape[1]] = cm
    rep = os.path.join(RESULTS_DIR, "test_report.txt")
    if os.path.exists(rep):
        for i, line in enumerate(open(rep).read().splitlines()[:11]):
            cv2.putText(canvas, line, (340, y0 + 25 + i * 21), cv2.FONT_HERSHEY_PLAIN, 1.25, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Press any key to go back", (980, 745), FONT, 0.6, (100, 100, 100), 1, cv2.LINE_AA)
    return canvas


def evaluate(model, win):
    """Runs the model on every FER-2013 test image and shows accuracy + confusion matrix."""
    files = [(f, ci) for ci, c in enumerate(CLASSES)
             for f in glob.glob(os.path.join(TEST_DIR, c, "*"))]
    if not files:
        img = np.full((200, 800, 3), 255, np.uint8)
        cv2.putText(img, f"Test folder not found: {TEST_DIR}", (20, 100), FONT, 0.8, (0, 0, 255), 2)
        return img
    y_true, y_pred, t0 = [], [], time.time()
    for start in range(0, len(files), 256):
        batch = files[start:start + 256]
        imgs = [cv2.resize(cv2.imread(f, cv2.IMREAD_GRAYSCALE), (IMG, IMG)) for f, _ in batch]
        y_pred += list(np.argmax(model.predict(np.stack(imgs)), axis=1))
        y_true += [c for _, c in batch]
        prog = np.full((120, 700, 3), 255, np.uint8)
        done = len(y_true) / len(files)
        cv2.putText(prog, f"Evaluating test images... {len(y_true)}/{len(files)}", (20, 45), FONT, 0.7, (0, 0, 0), 2)
        cv2.rectangle(prog, (20, 70), (680, 95), (200, 200, 200), -1)
        cv2.rectangle(prog, (20, 70), (20 + int(660 * done), 95), (0, 160, 0), -1)
        cv2.imshow(win, prog); cv2.waitKey(1)
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = (y_true == y_pred).mean()

    img = np.full((560, 980, 3), 255, np.uint8)
    cv2.putText(img, "Live Evaluation on FER-2013 Test Set", (20, 40), FONT, 0.95, (90, 40, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"Images: {len(y_true)}    Time: {time.time() - t0:.1f}s    Accuracy: {acc * 100:.1f}%",
                (20, 80), FONT, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    # confusion matrix
    cell, ox, oy = 110, 150, 150
    cv2.putText(img, "Predicted ->", (ox + 80, oy - 40), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "True", (20, oy + 20), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for j, c in enumerate(CLASSES):
        cv2.putText(img, c, (ox + j * cell + 18, oy - 10), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, c, (ox - 90, oy + j * cell + 60), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for i in range(n):
        for j in range(n):
            v = cm[i, j] / max(cm[i].sum(), 1)
            colour = tuple(int(255 - v * k) for k in (60, 160, 230))
            x0, y0 = ox + j * cell, oy + i * cell
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), colour, -1)
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), (150, 150, 150), 1)
            tc = (255, 255, 255) if v > 0.5 else (0, 0, 0)
            cv2.putText(img, str(cm[i, j]), (x0 + 25, y0 + 55), FONT, 0.7, tc, 2, cv2.LINE_AA)
            cv2.putText(img, f"{v * 100:.0f}%", (x0 + 35, y0 + 85), FONT, 0.5, tc, 1, cv2.LINE_AA)
    # per-class precision / recall / F1
    tx = 520
    cv2.putText(img, "class      precision  recall   F1", (tx, 170), FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    for i, c in enumerate(CLASSES):
        prec = cm[i, i] / max(cm[:, i].sum(), 1)
        rec = cm[i, i] / max(cm[i].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        cv2.putText(img, f"{c:<10} {prec:9.3f} {rec:8.3f} {f1:7.3f}", (tx, 210 + i * 35),
                    cv2.FONT_HERSHEY_PLAIN, 1.3, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "Happy is easiest; neutral and sad are", (tx, 360), FONT, 0.55, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, "often confused (also hard for humans).", (tx, 385), FONT, 0.55, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, "Press any key to go back", (700, 540), FONT, 0.6, (100, 100, 100), 1, cv2.LINE_AA)
    print(f"Test accuracy: {acc * 100:.1f}%\nConfusion matrix (rows = true {CLASSES}):\n{cm}")
    return img


# ------------------------------------------------------------------ main
def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if cap.isOpened() and cap.read()[0]:
        return cap
    cap.release()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--image")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--autosave", type=float, default=0,
                    help="save a snapshot every N seconds into ./snapshots_app (0 = off)")
    args = ap.parse_args()

    model = EmotionModel(args.model)
    win = "Happiness / Sadness Meter"

    if args.image:   # ---------- single photo
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Cannot read {args.image}")
        frame, res = analyse_frame(frame, model)
        for m in res:
            print(f"{m['label']} {m['percent']:.0f}%  (happy {m['happy']:.1f}%, neutral {m['neutral']:.1f}%, sad {m['sad']:.1f}%)")
        out = os.path.splitext(args.image)[0] + "_result.jpg"
        cv2.imwrite(out, frame)
        print(f"{len(res)} face(s). Saved {out}")
        cv2.imshow(win, frame); cv2.waitKey(0)
        return

    cam = args.camera
    cap = open_camera(cam) or open_camera(1 - cam if cam in (0, 1) else 0)
    if cap is None:
        raise SystemExit("No working camera found. Try --camera 0 or --camera 1")
    smooth, t0, show_help = {}, time.time(), True
    last_save = time.time()
    if args.autosave:
        os.makedirs("snapshots_app", exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        frame, res = analyse_frame(frame, model, smooth)
        if not res:
            smooth.clear()
            cv2.putText(frame, "No face detected", (20, 110), FONT, 1, (0, 0, 255), 2, cv2.LINE_AA)
        fps = 1 / max(time.time() - t0, 1e-6); t0 = time.time()
        cv2.putText(frame, f"FPS {fps:.0f}", (frame.shape[1] - 90, 25), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if show_help:
            put_box_text(frame, ["Q quit   S screenshot   C camera",
                                 "R results   E evaluate   H help"], 10, 5, 0.5)
        cv2.imshow(win, frame)
        if args.autosave and time.time() - last_save >= args.autosave:
            cv2.imwrite(f"snapshots_app/snap_{int(time.time())}.jpg", frame)
            last_save = time.time()
        key = cv2.waitKey(1) & 0xFF
        if os.path.exists("STOP"):            # create a file named STOP to close the app
            try: os.remove("STOP")
            except OSError: pass
            break
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            name = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(name, frame); print("saved", name)
        elif key == ord("h"):
            show_help = not show_help
        elif key == ord("c"):
            cap.release()
            cam = 0 if cam != 0 else 1
            cap = open_camera(cam) or open_camera(1 - cam)
            smooth.clear()
            if cap is None:
                raise SystemExit("Camera switch failed")
        elif key == ord("r"):
            cv2.imshow(win, results_screen()); cv2.waitKey(0)
        elif key == ord("e"):
            cv2.imshow(win, evaluate(model, win)); cv2.waitKey(0)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
