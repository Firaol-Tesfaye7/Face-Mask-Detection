"""End-to-end UI check of the 100% application with a real browser (Playwright + Chromium) and a FAKE webcam.
Needs: backend on :8000, frontend on :3000, ffmpeg-made /tmp/fake_camera.y4m (python scripts/make_fake_camera.py).
    pip install playwright && playwright install chromium
    python scripts/e2e_ui_check.py [--kill-backend-pid PID]
Screenshots -> documentation/figures/ui100_*.png, log -> results/api_tests/frontend_e2e_100.json"""
import argparse, json, os, signal, tempfile, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "documentation" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--kill-backend-pid", type=int); ap.add_argument("--video", default="/tmp/fake_camera.y4m"); ap.add_argument("--only", choices=["camera_error"], help="run just one scenario and merge it into the JSON log"); a = ap.parse_args()
scene = ROOT / "results/samples/fake_camera_scene.png"
import csv
rows = list(csv.DictReader(open(ROOT / "results/evaluation/test_predictions.csv")))
single = ROOT / [r for r in rows if r["true"] == "without_mask" and r["correct"] == "1"][5]["file"]
log = {"steps": {}, "console_errors": []}
FAKE = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-video-capture={a.video}"]

def camera_error_scenario(p):
    """A computer without a camera / permission denied (no fake device, no auto-accept)."""
    b2 = p.chromium.launch(); c2 = b2.new_context(permissions=[]); q = c2.new_page(); q.goto("http://localhost:3000"); q.wait_for_selector("text=Backend online", timeout=20000)
    q.get_by_role("tab", name="Live webcam").click(); q.get_by_role("button", name="Start camera").click()
    err = q.locator("[role=alert]", has=q.locator("h5", has_text="Camera")).first; err.wait_for(timeout=15000)
    log["steps"]["no_camera_or_denied"] = err.inner_text().replace("\n", " "); q.screenshot(path=FIG / "ui100_7_camera_error.png", full_page=True); b2.close()


if a.only == "camera_error":
    with sync_playwright() as p:
        camera_error_scenario(p)
    path = ROOT / "results/api_tests/frontend_e2e_100.json"; old = json.loads(path.read_text()); old["steps"]["no_camera_or_denied"] = log["steps"]["no_camera_or_denied"]
    path.write_text(json.dumps(old, indent=2)); print(log["steps"]["no_camera_or_denied"]); raise SystemExit(0)

with sync_playwright() as p:
    b = p.chromium.launch(args=FAKE); ctx = b.new_context(viewport={"width": 1280, "height": 900}, permissions=["camera"]); pg = ctx.new_page()
    pg.on("console", lambda m: log["console_errors"].append(m.text[:140]) if m.type == "error" else None)
    pg.goto("http://localhost:3000"); pg.wait_for_selector("text=Backend online", timeout=20000)
    log["steps"]["status_badge"] = pg.locator("text=Backend online").first.inner_text()
    pg.screenshot(path=FIG / "ui100_1_start.png", full_page=True)

    # --- photo tab: single face, then a 3-face group
    pg.set_input_files("#image-input", str(single)); pg.get_by_role("button", name="Find faces and check masks").click()
    pg.wait_for_selector("[data-testid=detect-result]", timeout=30000)
    log["steps"]["photo_single"] = {k: pg.locator(f"[data-testid=count-{k}]").inner_text() for k in ("total", "mask", "nomask")} | {"boxes_drawn": pg.locator("[data-testid=face-box]").count()}
    pg.screenshot(path=FIG / "ui100_2_photo_single.png", full_page=True)
    pg.get_by_role("button", name="Remove image").click()
    pg.set_input_files("#image-input", str(scene)); pg.get_by_role("button", name="Find faces and check masks").click()
    pg.wait_for_selector("[data-testid=detect-result]", timeout=30000)
    log["steps"]["photo_group"] = {k: pg.locator(f"[data-testid=count-{k}]").inner_text() for k in ("total", "mask", "nomask")} | {"boxes_drawn": pg.locator("[data-testid=face-box]").count()}
    pg.screenshot(path=FIG / "ui100_3_photo_group.png", full_page=True)

    # --- whole-image mode (milestone-1 behaviour retained)
    pg.get_by_role("button", name="Remove image").click(); pg.get_by_role("button", name="Whole image only").click()
    pg.set_input_files("#image-input", str(single)); pg.get_by_role("button", name="Classify whole image").click()
    pg.wait_for_selector("[data-testid=whole-result]", timeout=30000)
    log["steps"]["whole_image_mode"] = pg.locator("[data-testid=whole-result] p.text-3xl").inner_text()
    pg.get_by_role("button", name="Remove image").click(); pg.get_by_role("button", name="Find faces").click()

    # --- errors
    tmp = Path(tempfile.mkdtemp()); (tmp / "notes.txt").write_text("hello"); (tmp / "broken.png").write_bytes(b"not a real png")
    pg.set_input_files("#image-input", str(tmp / "notes.txt")); pg.wait_for_selector("text=not a supported image")
    log["steps"]["wrong_type"] = pg.locator("[role=alert]").first.inner_text().replace("\n", " ")
    pg.set_input_files("#image-input", str(tmp / "broken.png")); pg.wait_for_selector("img[alt='Selected image preview']")
    pg.get_by_role("button", name="Find faces and check masks").click(); pg.wait_for_selector("text=Could not analyse", timeout=15000)
    log["steps"]["corrupt_image"] = pg.locator("[role=alert]").first.inner_text().replace("\n", " ")
    pg.screenshot(path=FIG / "ui100_4_error.png", full_page=True)

    # --- webcam tab (fake camera showing the 3-face scene)
    pg.get_by_role("tab", name="Live webcam").click(); pg.get_by_role("button", name="Start camera").click()
    pg.wait_for_function("document.querySelector('[data-testid=cam-total]').innerText !== '–'", timeout=40000)
    time.sleep(4)
    cam = {k: pg.locator(f"[data-testid=cam-{k}]").inner_text() for k in ("total", "mask", "nomask", "latency", "fps")}
    cam["boxes_drawn"] = pg.locator("[data-testid=face-box]").count(); log["steps"]["webcam_running"] = cam
    pg.screenshot(path=FIG / "ui100_5_webcam.png", full_page=True)
    pg.get_by_role("button", name="Stop camera").click(); pg.wait_for_selector("text=Camera is off")
    log["steps"]["webcam_stopped"] = {"camera_off_message": True, "video_stream_released": pg.evaluate("document.querySelector('video').srcObject === null")}
    pg.get_by_role("tab", name="Photo").click(); pg.get_by_role("tab", name="Live webcam").click()   # tab switch must not start the camera
    log["steps"]["tab_switch_keeps_camera_off"] = pg.locator("text=Camera is off").count() == 1

    # --- mobile width
    m = ctx.new_page(); m.set_viewport_size({"width": 390, "height": 844}); m.goto("http://localhost:3000"); m.wait_for_selector("text=Backend online", timeout=20000)
    m.set_input_files("#image-input", str(scene)); m.get_by_role("button", name="Find faces and check masks").click(); m.wait_for_selector("[data-testid=detect-result]", timeout=30000)
    log["steps"]["mobile_photo_overflow"] = m.evaluate("document.documentElement.scrollWidth > window.innerWidth"); m.screenshot(path=FIG / "ui100_6_mobile.png", full_page=True)
    m.get_by_role("tab", name="Live webcam").click(); log["steps"]["mobile_webcam_overflow"] = m.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    b.close()

    camera_error_scenario(p)

    # --- backend goes away while the camera is running
    if a.kill_backend_pid:
        b3 = p.chromium.launch(args=FAKE); c3 = b3.new_context(permissions=["camera"]); r = c3.new_page(); r.goto("http://localhost:3000"); r.wait_for_selector("text=Backend online", timeout=20000)
        r.get_by_role("tab", name="Live webcam").click(); r.get_by_role("button", name="Start camera").click()
        r.wait_for_function("document.querySelector('[data-testid=cam-total]').innerText !== '–'", timeout=40000)
        os.kill(a.kill_backend_pid, signal.SIGTERM)
        r.wait_for_selector("text=Stopped after repeated failures", timeout=30000)
        log["steps"]["backend_lost_during_webcam"] = r.locator("[role=alert]").first.inner_text().replace("\n", " ")[:160]
        log["steps"]["camera_stopped_after_failures"] = r.locator("text=Camera is off").count() == 1
        r.wait_for_selector("text=Backend offline", timeout=20000); r.screenshot(path=FIG / "ui100_8_backend_lost.png", full_page=True); b3.close()
(ROOT / "results/api_tests/frontend_e2e_100.json").write_text(json.dumps(log, indent=2)); print(json.dumps(log, indent=2))
