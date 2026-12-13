import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="SmartMess AI", page_icon="🍽️", layout="wide")
DB_PATH = "mess_data.db"
STRENGTH = 250

# --- 60-30-10 HARMONIOUS MULTI-COLOR THEME ---
st.markdown("""
<style>
@import url('https://googleapis.com');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #0B0F19; color: #F1F5F9; }
[data-testid="stSidebar"] { background-color: #0E1424; border-right: 1px solid #1E293B; }

.hero-card {
    background: linear-gradient(120deg, #131B2E 0%, #0D3B36 55%, #1E293B 100%);
    border: 1px solid #10B98155;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 22px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
}
.hero-badge {
    display: inline-block;
    background: rgba(16, 185, 129, 0.18);
    color: #34D399;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 20px;
    margin-bottom: 8px;
    letter-spacing: 0.05em;
}
.stat-box {
    background: linear-gradient(145deg, #131B2E 0%, #0F1626 100%);
    border: 1px solid #23304D;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
}
.stat-top-emerald { border-top: 3px solid #10B981; }
.stat-top-amber { border-top: 3px solid #F59E0B; }
.stat-top-cyan { border-top: 3px solid #38BDF8; }
.stat-top-rose { border-top: 3px solid #F43F5E; }

.stat-lbl { font-size: 0.78rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.05em; }
.stat-num { font-size: 1.75rem; font-weight: 800; color: #FFFFFF; margin: 6px 0 4px 0; }
.c-emerald { color: #34D399; font-size: 0.82rem; font-weight: 600; }
.c-amber { color: #FBBF24; font-size: 0.82rem; font-weight: 600; }
.c-cyan { color: #38BDF8; font-size: 0.82rem; font-weight: 600; }
.c-rose { color: #FB7185; font-size: 0.82rem; font-weight: 600; }

.ing-pill {
    background: #131B2E;
    border: 1px solid #23304D;
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 13px 16px;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
</style>
""", unsafe_allow_html=True)

def get_conn():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS meal_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, meal_date TEXT, day_of_week INTEGER, meal_type TEXT, menu_tier INTEGER, is_exam INTEGER, rainy INTEGER, rsvp_count INTEGER, actual_headcount INTEGER, prepared_plates INTEGER)")
    c.execute("CREATE TABLE IF NOT EXISTS student_rsvps (id INTEGER PRIMARY KEY AUTOINCREMENT, roll_no TEXT, meal_date TEXT, meal_type TEXT, attending INTEGER, UNIQUE(roll_no, meal_date, meal_type))")
    c.execute("CREATE TABLE IF NOT EXISTS student_wallets (roll_no TEXT PRIMARY KEY, points INTEGER DEFAULT 0, redeemed_count INTEGER DEFAULT 0)")
    if c.execute("SELECT COUNT(*) FROM meal_logs").fetchone()[0] == 0:
        np.random.seed(42)
        rows = []
        start = datetime.now() - timedelta(days=90)
        for d in range(90):
            dt = start + timedelta(days=d)
            dow, wknd, exam, rain = dt.weekday(), int(dt.weekday() >= 5), int(20 <= d <= 30 or 65 <= d <= 75), int(np.random.rand() < 0.2)
            for m_name, base in [("Breakfast", 0.72), ("Lunch", 0.88), ("Dinner", 0.85)]:
                tier = int(np.random.choice([1, 2, 3], p=[0.25, 0.5, 0.25]))
                f = base - (0.14 * wknd) - (0.18 * exam) + (0.10 if tier == 3 else (-0.08 if tier == 1 else 0))
                act = int(np.clip(STRENGTH * f + np.random.normal(0, 6), 60, STRENGTH))
                rsvp = int(np.clip(act + np.random.randint(-8, 12), 50, STRENGTH))
                rows.append((dt.strftime("%Y-%m-%d"), dow, m_name, tier, exam, rain, rsvp, act, int(STRENGTH * 0.92)))
        c.executemany("INSERT INTO meal_logs VALUES (NULL,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

init_db()

@st.cache_data
def train_ml():
    conn = get_conn()
    df = pd.read_sql_query("SELECT * FROM meal_logs", conn)
    conn.close()
    enc = pd.get_dummies(df, columns=["meal_type"])
    for col in ["meal_type_Breakfast", "meal_type_Lunch", "meal_type_Dinner"]:
        if col not in enc:
            enc[col] = 0
    feats = ["day_of_week", "menu_tier", "is_exam", "rainy", "rsvp_count", "meal_type_Breakfast", "meal_type_Lunch", "meal_type_Dinner"]
    mdl = RandomForestRegressor(n_estimators=100, random_state=42).fit(enc[feats], enc["actual_headcount"])
    mae = mean_absolute_error(enc["actual_headcount"], mdl.predict(enc[feats]))
    return mdl, df, mae

model, hist_df, mae = train_ml()

st.sidebar.markdown("## 🍽️ SmartMess AI")
st.sidebar.caption("Sustainable Campus Dining")
st.sidebar.markdown("---")
portal = st.sidebar.radio("Navigation", ["🤖 Admin ML Predictor", "📱 Student Check-In", "📊 Waste Analytics"])
st.sidebar.markdown("---")
st.sidebar.info(f"**Hostel Strength:** {STRENGTH} Students\n\n**AI Accuracy:** ±{mae:.1f} plates")

if portal == "🤖 Admin ML Predictor":
    st.markdown("<div class='hero-card'><span class='hero-badge'>AI DEMAND FORECASTING</span><h2 style='margin:0;color:#FFF'>Kitchen Prep & Food Waste Predictor</h2><p style='margin:6px 0 0 0;color:#CBD5E1'>Balance Emerald sustainability targets with accurate meal preparation.</p></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    t_date = c1.date_input("Meal Date", datetime.now() + timedelta(days=1))
    m_type = c2.selectbox("Meal Session", ["Breakfast", "Lunch", "Dinner"])
    tier = int(c3.selectbox("Menu Popularity", ["1 - Basic (Upma/Khichdi)", "2 - Regular (Roti/Dal)", "3 - Special (Biryani/Paneer)"]).split(" - ")[0])
    c4, c5, c6 = st.columns(3)
    exam = c4.checkbox("Exam Week / Holiday")
    rain = c5.checkbox("Rainy Weather")
    conn = get_conn()
    rsvps = pd.read_sql_query("SELECT * FROM student_rsvps WHERE meal_date=? AND meal_type=?", conn, params=(t_date.strftime("%Y-%m-%d"), m_type))
    conn.close()
    default_in = max(20, STRENGTH - len(rsvps[rsvps["attending"] == 0]) - 15)
    rsvp_cnt = c6.number_input("Confirmed Student Check-Ins", 20, STRENGTH, default_in)

    vec = pd.DataFrame([{"day_of_week": t_date.weekday(), "menu_tier": tier, "is_exam": int(exam), "rainy": int(rain), "rsvp_count": rsvp_cnt, "meal_type_Breakfast": int(m_type == "Breakfast"), "meal_type_Lunch": int(m_type == "Lunch"), "meal_type_Dinner": int(m_type == "Dinner")}])
    pred = int(round(model.predict(vec)[0]))
    prep = int(round(pred * 1.03))
    static_cook = int(STRENGTH * 0.92)
    saved = max(0, static_cook - prep)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"<div class='stat-box stat-top-cyan'><div class='stat-lbl'>Predicted Turnout</div><div class='stat-num'>{pred} Plates</div><div class='c-cyan'>{(pred/STRENGTH)*100:.1f}% Expected</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='stat-box stat-top-amber'><div class='stat-lbl'>Cook With Buffer</div><div class='stat-num'>{prep} Plates</div><div class='c-amber'>+3% Safety Margin</div></div>", unsafe_allow_html=True)
    k3.markdown(f"<div class='stat-box stat-top-emerald'><div class='stat-lbl'>Waste Prevented</div><div class='stat-num'>{saved} Plates</div><div class='c-emerald'>~{saved*0.35:.1f} kg food saved</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='stat-box stat-top-emerald'><div class='stat-lbl'>Budget Saved</div><div class='stat-num'>₹{saved*45:,}</div><div class='c-emerald'>At ₹45 per plate</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    cl, cr = st.columns([1.2, 1], gap="large")
    with cl:
        st.subheader("📦 Raw Material Allocation")
        for nm, kg in [("Rice / Grains (120g/plate)", prep * 0.12), ("Wheat Flour / Atta (100g/plate)", prep * 0.10), ("Pulses / Dal (80g/plate)", prep * 0.08), ("Vegetables / Paneer (110g/plate)", prep * 0.11)]:
            st.markdown(f"<div class='ing-pill'><b>{nm}</b><span style='color:#38BDF8;font-weight:800;font-size:1.1rem'>{kg:.1f} kg</span></div>", unsafe_allow_html=True)
    with cr:
        st.subheader("📊 Static vs. AI Cooking")
        fig = go.Figure([
            go.Bar(name="Normal Cooking", x=[m_type], y=[static_cook], marker_color="#F43F5E"),
            go.Bar(name="AI Recommended", x=[m_type], y=[prep], marker_color="#10B981")
        ])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#131B2E", font=dict(color="#CBD5E1"), height=280, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

elif portal == "📱 Student Check-In":
    st.markdown("<div class='hero-card'><span class='hero-badge'>STUDENT PORTAL & REWARDS</span><h2 style='margin:0;color:#FFF'>Meal Check-In & Eco-Points Redemption</h2><p style='margin:6px 0 0 0;color:#CBD5E1'>Earn <b>+10 pts</b> for skipping Breakfast and <b>+15 pts</b> for skipping Lunch/Dinner. Redeem 50 pts for an upcoming meal treat!</p></div>", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1.05, 1.3], gap="large")
    
    with c1:
        st.subheader("1️⃣ Submit Meal Status")
        with st.form("rsvp_f", clear_on_submit=True):
            roll = st.text_input("Roll Number", placeholder="e.g., 1RV23CS042").strip().upper()
            dt = st.date_input("Date", datetime.now() + timedelta(days=1))
            ml = st.selectbox("Meal", ["Breakfast (+10 pts if skipped)", "Lunch (+15 pts if skipped)", "Dinner (+15 pts if skipped)"])
            meal_clean = ml.split(" ")[0]
            pts_value = 10 if meal_clean == "Breakfast" else 15
            
            st_opt = st.radio("Status", [f"Skip Meal (+{pts_value} Eco-Points)", "Yes, Attending Mess"])
            
            if st.form_submit_button("Submit Response", use_container_width=True) and roll:
                att_val = int(st_opt.startswith("Yes"))
                conn = get_conn()
                # Check if student already skipped this exact meal to prevent duplicate points
                existing = conn.execute("SELECT attending FROM student_rsvps WHERE roll_no=? AND meal_date=? AND meal_type=?",
                                        (roll, dt.strftime("%Y-%m-%d"), meal_clean)).fetchone()
                
                conn.execute("INSERT OR REPLACE INTO student_rsvps VALUES (NULL,?,?,?,?)",
                             (roll, dt.strftime("%Y-%m-%d"), meal_clean, att_val))
                conn.execute("INSERT OR IGNORE INTO student_wallets (roll_no, points, redeemed_count) VALUES (?, 0, 0)", (roll,))
                
                if att_val == 0 and (existing is None or existing[0] == 1):
                    conn.execute("UPDATE student_wallets SET points = points + ? WHERE roll_no = ?", (pts_value, roll))
                    msg = f"Saved! {roll} skipped {meal_clean} and earned +{pts_value} Eco-Points!"
                elif att_val == 1 and existing is not None and existing[0] == 0:
                    conn.execute("UPDATE student_wallets SET points = MAX(0, points - ?) WHERE roll_no = ?", (pts_value, roll))
                    msg = f"Updated! {roll} is now attending {meal_clean} (-{pts_value} pts reversed)."
                else:
                    msg = f"Saved attendance status for {roll} ({meal_clean} on {dt})."
                    
                conn.commit()
                conn.close()
                st.success(msg)
                st.rerun()

        st.markdown("---")
        st.subheader("🎁 Redeem Eco-Points for Upcoming Meal")
        w_roll = st.text_input("Enter Roll Number to Check Balance & Redeem", placeholder="e.g., 1RV23CS042", key="wallet_roll").strip().upper()
        if w_roll:
            conn = get_conn()
            wallet = conn.execute("SELECT points, redeemed_count FROM student_wallets WHERE roll_no = ?", (w_roll,)).fetchone()
            conn.close()
            curr_pts = wallet[0] if wallet else 0
            red_cnt = wallet[1] if wallet else 0
            
            st.markdown(f"<div class='stat-box stat-top-emerald' style='margin-bottom:12px;'><div class='stat-lbl'>Wallet Balance • {w_roll}</div><div class='stat-num'>{curr_pts} Eco-Points</div><div class='c-emerald'>Vouchers Redeemed: {red_cnt} • Cost: 50 pts / meal reward</div></div>", unsafe_allow_html=True)
            
            reward_choice = st.selectbox("Select Upcoming Meal Reward (50 Pts)", [
                "Free Paneer / Chicken Special Add-On",
                "Extra Dessert / Ice Cream Coupon",
                "₹50 Mess Fee Rebate Credit"
            ])
            up_meal = st.selectbox("Apply to Upcoming Meal", ["Tomorrow Lunch", "Tomorrow Dinner", "Tomorrow Breakfast"])
            
            if st.button("🎟️ Redeem 50 Eco-Points", use_container_width=True, disabled=(curr_pts < 50)):
                conn = get_conn()
                conn.execute("UPDATE student_wallets SET points = points - 50, redeemed_count = redeemed_count + 1 WHERE roll_no = ?", (w_roll,))
                conn.commit()
                conn.close()
                st.balloons()
                st.success(f"Voucher Generated for **{w_roll}**! Show this at the counter for **{reward_choice}** during **{up_meal}**.")
                st.rerun()
            if curr_pts < 50:
                st.caption(f"Need {50 - curr_pts} more Eco-Points to unlock a meal reward.")

    with c2:
        st.subheader("Daily Meal Check-In Log")
        d_col, m_col, r_col = st.columns([1.4, 1.3, 1.1])
        view_date = d_col.date_input("Date", datetime.now() + timedelta(days=1), key="view_checkin_date")
        view_meal = m_col.selectbox("Meal Filter", ["All Meals", "Breakfast", "Lunch", "Dinner"], key="view_checkin_meal")
        
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        btn_label = "🔄 Reset Day" if view_meal == "All Meals" else f"🔄 Reset {view_meal}"
        if r_col.button(btn_label, use_container_width=True):
            conn = get_conn()
            if view_meal == "All Meals":
                conn.execute("DELETE FROM student_rsvps WHERE meal_date = ?", (view_date.strftime("%Y-%m-%d"),))
            else:
                conn.execute("DELETE FROM student_rsvps WHERE meal_date = ? AND meal_type = ?", (view_date.strftime("%Y-%m-%d"), view_meal))
            conn.commit()
            conn.close()
            st.success(f"Reset {view_meal} check-ins for {view_date}!")
            st.rerun()

        conn = get_conn()
        if view_meal == "All Meals":
            feed = pd.read_sql_query("SELECT roll_no AS Roll_No, meal_date AS Date, meal_type AS Meal, attending FROM student_rsvps WHERE meal_date = ? ORDER BY id DESC", conn, params=(view_date.strftime("%Y-%m-%d"),))
        else:
            feed = pd.read_sql_query("SELECT roll_no AS Roll_No, meal_date AS Date, meal_type AS Meal, attending FROM student_rsvps WHERE meal_date = ? AND meal_type = ? ORDER BY id DESC", conn, params=(view_date.strftime("%Y-%m-%d"), view_meal))
        conn.close()

        if feed.empty:
            st.info(f"No check-ins recorded for {view_meal} on {view_date}.")
        else:
            dining_cnt = int((feed["attending"] == 1).sum())
            skip_cnt = int((feed["attending"] == 0).sum())
            st.caption(f"**{view_meal} ({view_date})**  •  Total: **{len(feed)}**  •  ✅ Dining: **{dining_cnt}**  •  🌱 Skipped: **{skip_cnt}**")
            
            feed.index = range(1, len(feed) + 1)
            def format_status(row):
                if row["attending"] == 1:
                    return "✅ Dining"
                pts = 10 if row["Meal"] == "Breakfast" else 15
                return f"🌱 Skipped (+{pts} pts)"
            feed["Status"] = feed.apply(format_status, axis=1)
            st.dataframe(feed[["Roll_No", "Date", "Meal", "Status"]], use_container_width=True, hide_index=False)


else:
    st.markdown("<div class='hero-card'><span class='hero-badge'>CONTINUOUS LEARNING</span><h2 style='margin:0;color:#FFF'>Waste Analytics & Model Retraining</h2><p style='margin:6px 0 0 0;color:#CBD5E1'>Filter waste trends by date range and log actual post-meal headcounts to retrain the AI.</p></div>", unsafe_allow_html=True)

    with st.expander("➕ Log Today's Actual Attendance"):
        with st.form("log_act"):
            a1, a2, a3, a4 = st.columns(4)
            ld = a1.date_input("Date", datetime.now())
            lm = a2.selectbox("Meal", ["Breakfast", "Lunch", "Dinner"])
            lp = a3.number_input("Prepared", 40, STRENGTH, 200)
            la = a4.number_input("Consumed", 40, STRENGTH, 185)
            if st.form_submit_button("Save & Retrain AI"):
                conn = get_conn()
                conn.execute("INSERT INTO meal_logs VALUES (NULL,?,?,?,2,0,0,?,?,?)", (ld.strftime("%Y-%m-%d"), ld.weekday(), lm, la, la, lp))
                conn.commit()
                conn.close()
                st.cache_data.clear()
                st.rerun()

    # --- DATE RANGE FILTER ---
    hist_df["dt_date"] = pd.to_datetime(hist_df["meal_date"]).dt.date
    min_d = hist_df["dt_date"].min()
    max_d = hist_df["dt_date"].max()

    f1, f2, f3 = st.columns([1.2, 1.2, 2])
    start_range = f1.date_input("Start Date", value=min_d, min_value=min_d, max_value=max_d)
    end_range = f2.date_input("End Date", value=max_d, min_value=min_d, max_value=max_d)

    filtered_df = hist_df[(hist_df["dt_date"] >= start_range) & (hist_df["dt_date"] <= end_range)].copy()

    if filtered_df.empty:
        st.warning("No meal records found in the selected date range. Please adjust Start Date or End Date.")
    else:
        filtered_df["waste_kg"] = (filtered_df["prepared_plates"] - filtered_df["actual_headcount"]).clip(lower=0) * 0.35
        num_days = filtered_df["meal_date"].nunique()

        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<div class='stat-box stat-top-rose'><div class='stat-lbl'>Cumulative Waste ({num_days} Days)</div><div class='stat-num'>{filtered_df['waste_kg'].sum():,.1f} kg</div><div class='c-rose'>{start_range} to {end_range}</div></div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='stat-box stat-top-amber'><div class='stat-lbl'>Avg Daily Waste</div><div class='stat-num'>{filtered_df.groupby('meal_date')['waste_kg'].sum().mean():.2f} kg</div><div class='c-amber'>Across 3 meals/day</div></div>", unsafe_allow_html=True)
        m3.markdown(f"<div class='stat-box stat-top-emerald'><div class='stat-lbl'>Filtered Meals</div><div class='stat-num'>{len(filtered_df)} Meals</div><div class='c-emerald'>Total DB: {len(hist_df)} meals</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow_df = filtered_df.groupby("day_of_week")["waste_kg"].mean().reset_index()
        dow_df["Day"] = dow_df["day_of_week"].apply(lambda x: days[x])

        fig = px.bar(
            dow_df,
            x="Day",
            y="waste_kg",
            title=f"Average Food Waste (kg) by Day of Week ({start_range} to {end_range})",
            labels={"waste_kg": "Avg Waste (kg)"},
            color="waste_kg",
            color_continuous_scale=["#10B981", "#F59E0B", "#F43F5E"]
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#131B2E", font=dict(color="#CBD5E1"), height=330)
        st.plotly_chart(fig, use_container_width=True)

