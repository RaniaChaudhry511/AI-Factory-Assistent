import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from agents import run_pipeline
from hitl import save_decision

st.set_page_config(page_title="SmartFactory Assistant", layout="wide")
st.title("SmartFactory Assistant")

st.subheader("Machine sensors")
air_temperature = st.number_input("Air temperature [K]", 250.0, 350.0, 298.0, 0.1)
process_temperature = st.number_input("Process temperature [K]", 250.0, 350.0, 308.0, 0.1)
rotational_speed = st.number_input("Rotational speed [rpm]", 500, 3000, 1500, 1)
torque = st.number_input("Torque [Nm]", 3.0, 80.0, 40.0, 0.1)
tool_wear = st.number_input("Tool wear [min]", 0, 300, 50, 1)
machine_type = st.selectbox("Type", ["L", "M", "H"])

uploaded_image = st.file_uploader("Product image", type=["jpg", "jpeg", "png"])
if uploaded_image is None:
    st.warning("No image uploaded. Vision inference will be unavailable.")
maintenance_note = st.text_area("Maintenance note")
issue = st.selectbox(
    "Issue",
    ["overheating", "vibration", "leak", "wear", "noise", "electrical"],
)
urgency = st.selectbox("Urgency", ["Low", "Medium", "High"])

if st.button("Run analysis"):
    image_path = None
    if uploaded_image is not None:
        upload_dir = (
            Path.home() / "AppData" / "Local" / "Temp" / "smartfactory_assistant"
        )
        upload_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(uploaded_image.name).suffix.lower()
        image_path = upload_dir / f"product_image{suffix}"
        image_path.write_bytes(uploaded_image.getvalue())

    inputs = {
        "image_path": str(image_path) if image_path is not None else None,
        "sensor_dict": {
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Type": machine_type,
        },
        "maintenance_note": maintenance_note,
        "issue": issue,
        "urgency": urgency,
    }
    st.session_state.pop("result", None)
    st.session_state["inputs"] = inputs
    try:
        st.session_state["result"] = run_pipeline(inputs)
    except TypeError as error:
        st.error(f"Analysis could not run: {error}")

if "result" in st.session_state:
    result = st.session_state["result"]
    st.subheader("AI recommendation")
    st.json(result)
    reason = st.text_area("Reason for human decision", key="decision_reason")
    approve, reject, modify = st.columns(3)
    for column, choice in zip((approve, reject, modify), ("APPROVE", "REJECT", "MODIFY")):
        if column.button(choice):
            save_decision(
                st.session_state["inputs"],
                ai_recommendation=result["action"],
                human_decision=choice,
                reason=reason,
            )
            st.success(f"Decision saved: {choice}")
