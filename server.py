import os
import sys
from pathlib import Path

from flask import Flask, json, render_template_string, request

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from agents import run_pipeline
from hitl import save_decision

app = Flask(__name__)

PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SmartFactory Assistant</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%8F%AD%3C/text%3E%3C/svg%3E">
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; padding: 32px; color: #302c3a; font: 16px/1.5 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: linear-gradient(135deg, #ffe2d4, #e8ddff); }
    main { max-width: 1100px; margin: 0 auto; }
    header { display: flex; align-items: center; justify-content: center; gap: 28px; margin: 0 auto 22px; padding: 30px 36px; border-radius: 24px; color: #fff; background: linear-gradient(115deg, #f47779, #b45bd0); box-shadow: 0 14px 32px rgba(104, 63, 117, .2); }
    .robot { position: relative; display: grid; width: 120px; height: 120px; flex: 0 0 120px; place-items: center; border-radius: 50%; background: rgba(255,255,255,.94); box-shadow: 0 0 34px rgba(255,255,255,.65), 0 8px 24px rgba(75,45,91,.18); font-size: 96px; line-height: 1; animation: robot-bob 2s ease-in-out infinite; }
    .wave { position: absolute; top: 4px; right: -5px; font-size: 34px; transform-origin: 50% 100%; animation: hand-wave 1.2s ease-in-out infinite; }
    .header-copy { text-align: left; }
    h1 { margin: 4px 0; color: #fff; font-size: clamp(2rem, 5vw, 3rem); }
    header p { margin: 8px 0 0; max-width: 680px; color: rgba(255,255,255,.92); }
    .production-line { position: relative; display: flex; justify-content: space-between; gap: 12px; max-width: 760px; margin: 0 auto 30px; padding: 22px 10px 12px; overflow: hidden; }
    .production-line::before { position: absolute; top: 43px; left: 0; right: 0; height: 3px; content: ""; background: #d3b5da; }
    .conveyor-block { position: relative; z-index: 1; width: 52px; height: 38px; flex: 0 1 52px; border: 2px solid #fff; border-radius: 10px; background: linear-gradient(145deg, #ffae91, #d18bd0); box-shadow: 0 5px 12px rgba(90, 63, 100, .15); animation: conveyor-slide 8s linear infinite; }
    .conveyor-block:nth-child(2) { animation-delay: .25s; } .conveyor-block:nth-child(3) { animation-delay: .5s; } .conveyor-block:nth-child(4) { animation-delay: .75s; } .conveyor-block:nth-child(5) { animation-delay: 1s; } .conveyor-block:nth-child(6) { animation-delay: 1.25s; }
    .gear { position: absolute; top: -19px; left: 50%; font-size: 19px; transform-origin: center; animation: gear-turn 12s linear infinite; }
    @keyframes conveyor-slide { from { translate: -8px 0; } to { translate: 8px 0; } }
    @keyframes gear-turn { to { rotate: 360deg; } }
    @keyframes robot-bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }
    @keyframes hand-wave { 0%, 100% { rotate: -15deg; } 50% { rotate: 20deg; } }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; scroll-behavior: auto !important; } .robot, .wave { animation: none !important; } }
    .cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; align-items: stretch; }
    .card { min-width: 0; padding: 28px; background: #fff; border: 1px solid rgba(255,255,255,.8); border-top: 5px solid #f47779; border-radius: 20px; box-shadow: 0 12px 32px rgba(83, 61, 93, .12); }
    .photo-card { border-top-color: #b48ad8; } .note-card { border-top-color: #78c9a2; }
    h2 { display: flex; align-items: center; gap: 10px; margin: 0 0 18px; color: #554363; font-size: 1.2rem; }
    .step-badge { display: inline-grid; width: 32px; height: 32px; place-items: center; border-radius: 50%; background: #ffe3de; color: #bd4d55; font-size: .95rem; }
    .photo-card .step-badge { background: #eee3fb; color: #7952a0; } .note-card .step-badge { background: #dcf4e8; color: #307b58; }
    .sensor-grid, .field-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    label { display: block; margin-bottom: 6px; color: #51485b; font-size: .9rem; font-weight: 650; }
    input, select, textarea { width: 100%; min-height: 44px; padding: 10px 12px; border: 1px solid #e3dce9; border-radius: 10px; background: #fff; color: #302c3a; font: 16px system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    input[type=file] { padding: 9px; }
    textarea { min-height: 145px; resize: vertical; }
    button { padding: 11px 18px; border: 0; border-radius: 12px; color: #fff; font: inherit; font-weight: 700; cursor: pointer; transition: transform .18s ease, box-shadow .18s ease, filter .18s ease; }
    button:hover { transform: translateY(-2px); filter: brightness(1.04); box-shadow: 0 7px 16px rgba(60, 42, 67, .18); }
    .primary { margin-top: 20px; background: linear-gradient(110deg, #f47779, #e95d8e); }
    .approve { background: #29956b; } .reject { background: #dc5361; } .modify { background: #d89426; }
    .warning { margin: 0 0 18px; padding: 14px 18px; border: 1px solid #f3d37b; border-radius: 12px; background: #fff6d8; color: #765516; }
    .result { margin-top: 24px; }
    .badge { display: inline-block; padding: 7px 14px; border-radius: 999px; font-weight: 800; letter-spacing: .04em; }
    .badge.stop { background: #ffe0e2; color: #b72b3d; } .badge.inspect { background: #fff0cc; color: #94600b; } .badge.continue { background: #d9f3e5; color: #18764d; }
    details { margin: 18px 0; } summary { color: #64536e; font-weight: 650; cursor: pointer; }
    pre { overflow-x: auto; padding: 16px; border-radius: 12px; background: #f8f6fa; white-space: pre-wrap; overflow-wrap: anywhere; }
    .decision-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }
    .success { max-width: 680px; margin: 8vh auto; padding: 28px; border-radius: 20px; background: #fff; box-shadow: 0 12px 32px rgba(83, 61, 93, .12); }
    .success p { padding: 14px; border-radius: 12px; background: #d9f3e5; color: #18764d; }
    a { color: #b83e70; font-weight: 700; }
    @media (max-width: 760px) { body { padding: 20px; } .cards, .sensor-grid, .field-grid { grid-template-columns: 1fr; } .card { padding: 24px; } header { padding: 26px 18px; } }
    @media (max-width: 639px) { header { flex-direction: column; gap: 18px; text-align: center; } .header-copy { text-align: center; } header p { margin-right: auto; margin-left: auto; } }
    @media (max-width: 420px) { body { padding: 14px; } .card { padding: 20px; } .production-line { gap: 7px; } .conveyor-block { height: 32px; } .production-line::before { top: 40px; } }
  </style>
</head>
<body>
  <main>
    <header><div class="robot" aria-hidden="true">🤖<span class="wave">👋</span></div><div class="header-copy"><h1>SmartFactory Assistant</h1><p>Machine risk, product photo and maintenance note in one place. The final decision rests with the supervisor.</p></div></header>
    <div class="production-line" aria-hidden="true">
      <span class="conveyor-block"></span><span class="conveyor-block"></span><span class="conveyor-block"><span class="gear">⚙️</span></span>
      <span class="conveyor-block"></span><span class="conveyor-block"></span><span class="conveyor-block"></span>
    </div>
    {% if warning %}<p class="warning" role="alert">⚠️ {{ warning }}</p>{% endif %}
    <form method="post" action="/analyze" enctype="multipart/form-data">
      <div class="cards">
        <section class="card sensor-card">
          <h2><span class="step-badge">1</span>Machine sensors</h2>
          <div class="sensor-grid">
            <div><label>Air temperature [K]</label><input type="number" step="0.1" name="air_temperature" value="{{ values.get('air_temperature', 298.0) }}" required></div>
            <div><label>Process temperature [K]</label><input type="number" step="0.1" name="process_temperature" value="{{ values.get('process_temperature', 308.0) }}" required></div>
            <div><label>Rotational speed [rpm]</label><input type="number" step="1" name="rotational_speed" value="{{ values.get('rotational_speed', 1500) }}" required></div>
            <div><label>Torque [Nm]</label><input type="number" step="0.1" name="torque" value="{{ values.get('torque', 40.0) }}" required></div>
            <div><label>Tool wear [min]</label><input type="number" step="1" name="tool_wear" value="{{ values.get('tool_wear', 50) }}" required></div>
            <div><label>Type</label><select name="machine_type">{% for value in ["L", "M", "H"] %}<option {% if values.get('machine_type', 'L') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
          </div>
        </section>
        <section class="card photo-card">
          <h2><span class="step-badge">2</span>Product photo</h2>
          <label for="image">Upload a casting image (JPG or PNG)</label>
          <input id="image" type="file" name="image" accept=".jpg,.jpeg,.png">
        </section>
        <section class="card note-card">
          <h2><span class="step-badge">3</span>Maintenance note</h2>
          <label for="maintenance_note">What did you observe?</label>
          <textarea id="maintenance_note" name="maintenance_note">{{ values.get('maintenance_note', '') }}</textarea>
          <div class="field-grid" style="margin-top:14px">
            <div><label>Issue</label><select name="issue">{% for value in ["overheating", "vibration", "leak", "wear", "noise", "electrical"] %}<option {% if values.get('issue', 'overheating') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
            <div><label>Urgency</label><select name="urgency">{% for value in ["Low", "Medium", "High"] %}<option {% if values.get('urgency', 'Low') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
          </div>
        </section>
      </div>
      <button class="primary" type="submit">Run analysis</button>
    </form>
    {% if result_json %}
    <section class="card result">
      <h2>Analysis result</h2>
      <p>Final action: <span class="badge {{ result.get('action', '')|lower }}">{{ result.get('action', '') }}</span></p>
      <details><summary>View full analysis details</summary><pre>{{ result_json }}</pre></details>
      <form method="post" action="/decision">
        <input type="hidden" name="inputs_json" value="{{ inputs_json }}">
        <input type="hidden" name="ai_recommendation" value="{{ result.get('action', '') }}">
        <label for="reason">Reason for human decision</label>
        <textarea id="reason" name="reason"></textarea>
        <div class="decision-actions">
          <button class="approve" name="human_decision" value="APPROVE">APPROVE</button>
          <button class="reject" name="human_decision" value="REJECT">REJECT</button>
          <button class="modify" name="human_decision" value="MODIFY">MODIFY</button>
        </div>
      </form>
    </section>
    {% endif %}
  </main>
</body>
</html>
"""

SUCCESS_TEMPLATE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Decision saved</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%8F%AD%3C/text%3E%3C/svg%3E">
<style>body{font:16px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;min-height:100vh;margin:0;padding:40px 20px;background:linear-gradient(135deg,#ffe2d4,#e8ddff);color:#302c3a}.success{max-width:680px;margin:8vh auto;padding:28px;border-radius:20px;background:#fff;box-shadow:0 12px 32px rgba(83,61,93,.12)}.success p{padding:14px;border-radius:12px;background:#d9f3e5;color:#18764d}a{color:#b83e70;font-weight:700}</style>
</head><body><section class="success"><p>Human decision saved: {{ decision }}</p><a href="/">Return to analysis</a></section></body></html>
"""


def render_page(warning=None, result=None, inputs=None):
    return render_template_string(
        PAGE_TEMPLATE,
        warning=warning,
        result=result,
        result_json=json.dumps(result, indent=2, ensure_ascii=False) if result else None,
        inputs_json=json.dumps(inputs, ensure_ascii=False) if inputs else "",
        values=inputs or {},
    )


@app.get("/")
def home():
    return render_page()


@app.post("/analyze")
def analyze():
    uploaded_image = request.files.get("image")
    if uploaded_image is None or not uploaded_image.filename:
        return render_page("Please upload a casting image first.")

    try:
        sensor_dict = {
            "Air temperature [K]": float(request.form["air_temperature"]),
            "Process temperature [K]": float(request.form["process_temperature"]),
            "Rotational speed [rpm]": float(request.form["rotational_speed"]),
            "Torque [Nm]": float(request.form["torque"]),
            "Tool wear [min]": float(request.form["tool_wear"]),
            "Type": request.form["machine_type"],
        }
    except (KeyError, ValueError):
        return render_page("Please enter valid sensor values."), 400

    suffix = Path(uploaded_image.filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        return render_page("Please upload a JPG or PNG casting image."), 400
    temp_dir = (
        Path.home() / "AppData" / "Local" / "Temp" / "smartfactory_assistant"
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    image_path = temp_dir / f"casting_upload{suffix}"
    image_path.write_bytes(uploaded_image.read())

    inputs = {
        "image_path": str(image_path),
        "sensor_dict": sensor_dict,
        "maintenance_note": request.form.get("maintenance_note", ""),
        "issue": request.form.get("issue", ""),
        "urgency": request.form.get("urgency", ""),
    }
    result = run_pipeline(inputs)
    return render_page(result=result, inputs=inputs)


@app.post("/decision")
def decision():
    try:
        inputs = json.loads(request.form["inputs_json"])
        if not isinstance(inputs, dict):
            raise ValueError("Submitted inputs must be a JSON object.")
        human_decision = request.form["human_decision"]
        save_decision(
            inputs,
            ai_recommendation=request.form["ai_recommendation"],
            human_decision=human_decision,
            reason=request.form.get("reason", ""),
        )
    except (KeyError, ValueError) as error:
        return render_page(f"Could not save decision: {error}"), 400
    return render_template_string(SUCCESS_TEMPLATE, decision=human_decision)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
