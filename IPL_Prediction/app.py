import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ---------------- LOAD FILES ---------------- #
MODEL_PATH = "linear_regressor (3).pkl"
SCALER_PATH = "scaler (1).pkl"

model = pickle.load(open(MODEL_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

# ---------------- STREAMLIT UI ---------------- #
st.set_page_config(page_title="IPL Score Predictor", layout="centered")
st.title("🏏 IPL Score Prediction (ML Regression)")
st.markdown("Predict realistic IPL scores following **official IPL rules**")

# ---------------- TEAM LIST ---------------- #
teams = [
    'Kolkata Knight Riders', 'Chennai Super Kings', 'Rajasthan Royals',
    'Mumbai Indians', 'Kings XI Punjab', 'Royal Challengers Bangalore',
    'Delhi Daredevils', 'Sunrisers Hyderabad'
]

consistent_teams = teams

# ---------------- USER INPUTS ---------------- #
batting_team = st.selectbox("🏏 Batting Team", teams)
bowling_team = st.selectbox("🎯 Bowling Team", teams)

overs = st.number_input("Overs Completed", min_value=0.0, max_value=20.0, step=0.1)
runs = st.number_input("Current Score", min_value=0)
wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10)

runs_last_5 = st.number_input("Runs in Last 5 Overs", min_value=0)
wickets_last_5 = st.number_input("Wickets in Last 5 Overs", min_value=0, max_value=5)

# ---------------- VALIDATIONS ---------------- #
error = False

if batting_team == bowling_team:
    st.error("❌ Batting and Bowling teams cannot be the same")
    error = True

decimal = round(overs % 1, 1)
if decimal not in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    st.error("❌ Overs must be in X.0 to X.5 format")
    error = True

if wickets > 10:
    st.error("❌ Wickets cannot be more than 10")
    error = True

if runs_last_5 > runs:
    st.error("❌ Runs in last 5 overs cannot exceed total runs")
    error = True

if wickets_last_5 > wickets:
    st.error("❌ Wickets in last 5 overs cannot exceed fallen wickets")
    error = True

balls_bowled = int(overs * 6)
if runs > balls_bowled * 6:
    st.error("❌ Unrealistic score: exceeds max possible runs")
    error = True

# ---------------- PREDICTION ---------------- #
if st.button("🔮 Predict Final Score"):

    if error:
        st.warning("⚠️ Please fix the errors above before predicting.")
    
    elif overs >= 20 or wickets >= 10:
        st.warning("⚠️ Innings already completed. Prediction not possible.")
    
    else:
        overs_remaining = 20 - overs
        wickets_remaining = 10 - wickets

        # ---------------- TEAM ONE-HOT ENCODING ---------------- #
        team_df = pd.DataFrame(
            [[batting_team, bowling_team]],
            columns=['batting_team', 'bowling_team']
        )

        team_encoded = pd.get_dummies(team_df, columns=['batting_team', 'bowling_team'])

        expected_batting = [f'batting_team_{team}' for team in consistent_teams]
        expected_bowling = [f'bowling_team_{team}' for team in consistent_teams]
        expected_columns = expected_batting + expected_bowling

        team_encoded = team_encoded.reindex(columns=expected_columns, fill_value=0)
        team_features = team_encoded.values

        # ---------------- NUMERICAL FEATURES ---------------- #
        numerical_features = np.array([
            runs,
            wickets,
            overs,
            runs_last_5,
            wickets_last_5
        ]).reshape(1, -1)

        # Combine numerical + team features
        final_input = np.concatenate([numerical_features, team_features], axis=1)

        # Scale input
        scaled_input = scaler.transform(final_input)

        # Raw model prediction
        raw_prediction = int(model.predict(scaled_input)[0])

        # ---------------- MOMENTUM & WICKET ADJUSTMENT ---------------- #
        current_rr = runs / overs if overs > 0 else 0.1
        recent_rr = (runs_last_5 / 5) if overs >= 5 else current_rr

        # Momentum factor capped to 0.5 - 2
        momentum_factor = min(max(recent_rr / (current_rr + 1e-5), 0.5), 2)

        # Wickets factor
        wicket_factor = (10 - wickets) / 10

        # Adjust prediction based on momentum and wickets in hand
        adjusted_prediction = raw_prediction + int(overs_remaining * current_rr * momentum_factor * wicket_factor)

        # ---------------- CRICKET CONSTRAINTS ---------------- #
        MIN_RUN_RATE = 6
        min_score = runs + int(overs_remaining * MIN_RUN_RATE)

        # MAX run rate depends on wickets left
        if wickets_remaining >= 7:
            MAX_RUN_RATE = 10
        elif wickets_remaining >= 4:
            MAX_RUN_RATE = 9
        else:
            MAX_RUN_RATE = 8

        max_realistic_score = runs + int(overs_remaining * MAX_RUN_RATE)

        # Absolute ceiling
        absolute_max = runs + int(overs_remaining * 36)

        # Clamp adjusted prediction
        prediction = max(adjusted_prediction, min_score)
        prediction = min(prediction, max_realistic_score)
        prediction = min(prediction, absolute_max)

        # ---------------- FINAL OUTPUT ---------------- #
        st.success(f"🏆 Predicted Final Score: {prediction} Runs")
        st.caption(
            f"Raw Model Prediction: {raw_prediction} | "
            f"Momentum Factor: {momentum_factor:.2f} | "
            f"Wickets Remaining: {wickets_remaining} | "
            f"Overs Remaining: {overs_remaining}"
        )
