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
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 860px; margin: 32px auto; padding: 0 20px; color: #17212b; }
    h1, h2 { color: #173b57; }
    form, section { background: #f5f8fa; border: 1px solid #dce5eb; border-radius: 10px; padding: 20px; margin: 18px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; }
    label { display: block; font-weight: 600; margin-bottom: 5px; }
    input, select, textarea { box-sizing: border-box; width: 100%; padding: 9px; border: 1px solid #aebdc8; border-radius: 5px; }
    textarea { min-height: 90px; }
    button { background: #176b87; color: white; border: 0; border-radius: 5px; padding: 10px 16px; margin: 8px 8px 0 0; cursor: pointer; }
    .warning { background: #fff3cd; padding: 12px; border-radius: 5px; }
    .success { background: #d7f0df; padding: 12px; border-radius: 5px; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; background: white; padding: 14px; border-radius: 5px; }
  </style>
</head>
<body>
  <h1>SmartFactory Assistant</h1>
  {% if warning %}<p class="warning">{{ warning }}</p>{% endif %}
  <form method="post" action="/analyze" enctype="multipart/form-data">
    <h2>Machine sensors</h2>
    <div class="grid">
      <div><label>Air temperature [K]</label><input type="number" step="0.1" name="air_temperature" value="{{ values.get('air_temperature', 298.0) }}" required></div>
      <div><label>Process temperature [K]</label><input type="number" step="0.1" name="process_temperature" value="{{ values.get('process_temperature', 308.0) }}" required></div>
      <div><label>Rotational speed [rpm]</label><input type="number" step="1" name="rotational_speed" value="{{ values.get('rotational_speed', 1500) }}" required></div>
      <div><label>Torque [Nm]</label><input type="number" step="0.1" name="torque" value="{{ values.get('torque', 40.0) }}" required></div>
      <div><label>Tool wear [min]</label><input type="number" step="1" name="tool_wear" value="{{ values.get('tool_wear', 50) }}" required></div>
      <div><label>Type</label><select name="machine_type">{% for value in ["L", "M", "H"] %}<option {% if values.get('machine_type', 'L') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
    </div>
    <p><label>Product image (JPG/PNG)</label><input type="file" name="image" accept=".jpg,.jpeg,.png"></p>
    <p><label>Maintenance note</label><textarea name="maintenance_note">{{ values.get('maintenance_note', '') }}</textarea></p>
    <div class="grid">
      <div><label>Issue</label><select name="issue">{% for value in ["overheating", "vibration", "leak", "wear", "noise", "electrical"] %}<option {% if values.get('issue', 'overheating') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
      <div><label>Urgency</label><select name="urgency">{% for value in ["Low", "Medium", "High"] %}<option {% if values.get('urgency', 'Low') == value %}selected{% endif %}>{{ value }}</option>{% endfor %}</select></div>
    </div>
    <button type="submit">Run analysis</button>
  </form>
  {% if result_json %}
  <section>
    <h2>Analysis result</h2>
    <p><strong>Final action:</strong> {{ result.get('action', '') }}</p>
    <pre>{{ result_json }}</pre>
    <form method="post" action="/decision">
      <input type="hidden" name="inputs_json" value="{{ inputs_json }}">
      <input type="hidden" name="ai_recommendation" value="{{ result.get('action', '') }}">
      <label>Reason for human decision</label>
      <textarea name="reason"></textarea>
      <button name="human_decision" value="APPROVE">APPROVE</button>
      <button name="human_decision" value="REJECT">REJECT</button>
      <button name="human_decision" value="MODIFY">MODIFY</button>
    </form>
  </section>
  {% endif %}
</body>
</html>
"""

SUCCESS_TEMPLATE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Decision saved</title>
<style>body{font:16px system-ui,sans-serif;max-width:700px;margin:40px auto;padding:0 20px}.success{background:#d7f0df;padding:14px;border-radius:6px}</style>
</head><body><p class="success">Human decision saved: {{ decision }}</p><a href="/">Return to analysis</a></body></html>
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
