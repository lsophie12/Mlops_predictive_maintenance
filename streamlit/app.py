import os

import requests

import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Configuration de l'application
st.set_page_config(page_title="Maintenance prédictive", page_icon="🔧")
st.markdown(
    """
    <style>
    .stButton > button,
    .stFormSubmitButton > button {
        width: 100%;
        background-color: #1769aa;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        padding: 0.65rem 1rem;
        border-radius: 0.5rem;
        border: none;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #0d4775;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Maintenance prédictive")

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "prediction_request" not in st.session_state:
    st.session_state.prediction_request = None
if "form_version" not in st.session_state:
    st.session_state.form_version = 0

if st.session_state.prediction_result is None:
    st.write("Renseignez les caractéristiques de la machine à analyser.")
    with st.form(f"prediction_form_{st.session_state.form_version}"):
        left_column, right_column = st.columns(2)

        with left_column:
            machine_id = st.text_input("Identifiant de la machine (facultatif)")
            machine_type = st.selectbox("Type de machine", ["L", "M", "H"])
            air_temperature = st.number_input(
                "Température de l'air (K)", value=300.0, step=0.1, format="%.1f"
            )
            process_temperature = st.number_input(
                "Température du processus (K)",
                value=310.0,
                step=0.1,
                format="%.1f",
            )

        with right_column:
            rotational_speed = st.number_input(
                "Vitesse de rotation (tr/min)", value=1500, step=1, format="%d"
            )
            torque = st.number_input(
                "Couple (Nm)", value=40.0, step=0.1, format="%.1f"
            )
            tool_wear = st.number_input(
                "Usure de l'outil (min)", value=100, step=1, format="%d"
            )

        submitted = st.form_submit_button("Prédire", use_container_width=True)

    if submitted:
        payload = {
            "machine_id": machine_id or None,
            "type": machine_type,
            "air_temperature_k": air_temperature,
            "process_temperature_k": process_temperature,
            "rotational_speed_rpm": rotational_speed,
            "torque_nm": torque,
            "tool_wear_min": tool_wear,
        }
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            response.raise_for_status()
            st.session_state.prediction_request = payload
            st.session_state.prediction_result = response.json()
            st.rerun()
        except requests.RequestException as error:
            st.error(f"Impossible de contacter l'API : {error}")
else:
    result = st.session_state.prediction_result
    request = st.session_state.prediction_request
    st.subheader("Résultat de la prédiction")
    probability = result["failure_probability"]
    st.metric("Probabilité de défaillance", f"{probability:.1%}")
    if result["prediction"] == 1:
        st.error("Risque de défaillance détecté")
    else:
        st.success("Aucune défaillance détectée")
    st.caption(
        f"Modèle : {result.get('model_version', result.get('model', 'inconnu'))} · "
        f"Seuil : {result['threshold']:.3f}"
    )

    st.subheader("Caractéristiques analysées")
    left_column, right_column = st.columns(2)
    with left_column:
        st.write(f"**Identifiant :** {request['machine_id'] or 'Non renseigné'}")
        st.write(f"**Type :** {request['type']}")
        st.write(f"**Température de l'air :** {request['air_temperature_k']} K")
        st.write(
            f"**Température du processus :** "
            f"{request['process_temperature_k']} K"
        )
    with right_column:
        st.write(
            f"**Vitesse de rotation :** "
            f"{request['rotational_speed_rpm']} tr/min"
        )
        st.write(f"**Couple :** {request['torque_nm']} Nm")
        st.write(f"**Usure de l'outil :** {request['tool_wear_min']} min")

    if st.button("Faire une nouvelle prédiction", use_container_width=True):
        st.session_state.prediction_result = None
        st.session_state.prediction_request = None
        st.session_state.form_version += 1
        st.rerun()
