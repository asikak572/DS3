import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
import xgboost as xgb
import lightgbm as lgb
import os
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from flask import send_file
from datetime import datetime

app = Flask(__name__)
CORS(app)

models = {"xgb": None, "lgb": None}
latest_inference = []
latest_shap_plot = None 
risk_timeline = []  # stores {time, max_risk, top_zone} every second
peak_zones = {}  # tracks worst-ever risk per zone across whole simulation

zone_history = {}   # {zone_id: [ {density, velocity_avg, turbulence, pressure, risk_score}, ... ]} — last 10 steps
latest_recommendations = []  # generated every ingest cycle
latest_gates = []   # gates sent from app.js

def load_models():
    print("Loading Regression Models...")
    if os.path.exists("model_xgb_reg.json"):
        models['xgb'] = xgb.XGBRegressor() # LOAD REGRESSOR
        models['xgb'].load_model("model_xgb_reg.json")
        print("✅ XGBoost Regressor Active")
        
    if os.path.exists("model_lgb_reg.txt"):
        models['lgb'] = lgb.Booster(model_file="model_lgb_reg.txt")
        print("✅ LightGBM Regressor Active")

def extract_features(payload):
    agents = payload.get('agents', [])
    zone_groups = {}
    
    for a in agents:
        z_id = a.get('zoneId')
        if not z_id: continue
        state = a.get('state', 'unknown')
        if z_id not in zone_groups:
            zone_groups[z_id] = {'count': 0, 'vx': [], 'vy': [], 
                                'attending': 0, 'egress': 0}
        zone_groups[z_id]['count'] += 1
        zone_groups[z_id][state] = zone_groups[z_id].get(state, 0) + 1
        vel = a.get('vel') or [0, 0]
        zone_groups[z_id]['vx'].append(vel[0])
        zone_groups[z_id]['vy'].append(vel[1])

    features = []
    for zid, stats in zone_groups.items():
        count = stats['count']
        if count == 0: continue
        
        # --- CALIBRATION ---
        # 1. Density: 40 agents = 4.0 Density
        density = count / 10.0  
        attending = stats.get('attending', 0)
        attending_ratio = attending / count
        if attending_ratio > 0.8:
            if density < 20.0:
                continue  # Normal event crowd, not a risk zone
        
        vx_arr = np.array(stats['vx'])
        vy_arr = np.array(stats['vy'])
        speeds = np.sqrt(vx_arr**2 + vy_arr**2)
        
        # 2. Velocity (scaled)
        velocity_avg = np.mean(speeds) * 50.0 
        
        # 3. Turbulence
        turbulence = np.std(speeds) * 100.0
        
        # 4. Pressure
        pressure = density * turbulence

        features.append({
            'zone_id': zid,
            'density': density,
            'velocity_avg': velocity_avg,
            'turbulence': turbulence,
            'pressure': pressure
        })
        
    if not features: return pd.DataFrame()
    return pd.DataFrame(features)

def generate_shap_plot(model, X_data):
    global latest_shap_plot
    try:
        # Generate plot code (same as before)
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor('#1f2833')
        ax.set_facecolor('#1f2833')
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_data)
        shap.summary_plot(shap_values, X_data, plot_type="bar", show=False, color='#66fcf1')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', facecolor='#1f2833')
        buf.seek(0)
        latest_shap_plot = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close()
        buf.close()
    except: pass

def compute_recommendations(zone_history, latest_inference, gates, barricades):
    recommendations = []

    # Separate open and closed gates
    open_exits   = [g for g in gates if g.get('type') == 'exit'  and g.get('open') == True]
    closed_exits = [g for g in gates if g.get('type') == 'exit'  and g.get('open') == False]
    open_entries = [g for g in gates if g.get('type') == 'entry' and g.get('open') == True]
    all_exits    = [g for g in gates if g.get('type') == 'exit']

    has_barricades = len(barricades) > 0

    # Build attending ratio map from latest_inference for filtering
    inference_map = {z.get('zone_id'): z for z in latest_inference}

    for zone_id, history in zone_history.items():

        # Skip VENUE zone — it's the whole target area aggregate, not a real street zone
        if zone_id == 'VENUE':
            continue

        if len(history) < 5:
            continue  # Need at least 5 steps to detect a trend

        risk_values = [h.get('risk_score', 0) for h in history]
        current  = risk_values[-1]
        earliest = risk_values[0]
        n        = len(risk_values)

        # Slope per real second (each step = 1 real second = 10 sim seconds)
        slope = (risk_values[-1] - risk_values[0]) / n

        # Project 30 simulation-seconds ahead
        # Each step = 10 sim-sec, so slope * 3 = 30 sim-sec projection
        projected = min(1.0, max(0.0, current + slope * 3))

        level  = None
        trend  = None
        action = None

        if slope > 0.015 and projected > 0.7:
            level = "URGENT"
            trend = "rising fast"

            if closed_exits:
                # Recommend opening a closed exit gate
                g = closed_exits[0]
                action = f"Exit Gate {g['id']} is CLOSED — open it immediately to relieve {zone_id}"
            elif open_exits:
                # All exits open — send personnel
                action = f"All exits open but {zone_id} is critically filling — deploy safety personnel now"
            else:
                action = f"No exit gates available near {zone_id} — create emergency exit immediately"

            if has_barricades:
                action += f". NOTE: {len(barricades)} barricade(s) active — may be blocking crowd flow"

        elif slope > 0.008 and projected > 0.4:
            level = "WATCH"
            trend = "building up"

            if open_entries:
                g = open_entries[0]
                action = f"Slow intake at Entry Gate {g['id']} — crowd building in {zone_id}"
            else:
                action = f"Monitor {zone_id} closely — crowd density increasing"

            if has_barricades:
                action += f". Check if barricade is causing bottleneck near {zone_id}"

        elif slope < -0.01 and current < 0.4:
            level = "STABLE"
            trend = "easing"
            action = f"{zone_id} is clearing — no action needed"

        elif current > 0.7:
            level = "URGENT"
            trend = "critically high"

            if closed_exits:
                g = closed_exits[0]
                action = f"Exit Gate {g['id']} is CLOSED — open it now, {zone_id} is at critical density"
            else:
                action = f"{zone_id} is critically dense — dispatch safety personnel immediately"

        else:
            continue  # Skip safe stable zones

        recommendations.append({
            "zone_id":        zone_id,
            "level":          level,
            "trend":          trend,
            "current_risk":   round(current * 100),
            "projected_risk": round(projected * 100),
            "from_risk":      round(earliest * 100),
            "action":         action
        })

    # Sort: URGENT first, then WATCH, then STABLE
    order = {"URGENT": 0, "WATCH": 1, "STABLE": 2}
    recommendations.sort(key=lambda r: order.get(r['level'], 3))
    return recommendations[:6]

@app.route('/ingest', methods=['POST'])
def ingest():
    global latest_inference
    try:
        df = extract_features(request.json)
        # --- VENUE-LEVEL RISK ASSESSMENT ---
        venue = request.json.get('venue', {})
        if venue and venue.get('areaM2', 0) > 0:
            venue_count = venue.get('agentCount', 0)
            venue_area  = venue.get('areaM2', 1)
            venue_density = venue_count / (venue_area / 100)  # per 100m²

            attending = venue.get('attendingCount', 0)
            egress    = venue.get('egressCount', 0)
            attending_ratio = attending / venue_count if venue_count > 0 else 1.0

            # Only flag venue as risky if people are actively trying to exit
            # into a high-density situation (not just attending)
            if attending_ratio < 0.5 and venue_density > 3.0:
                venue_row = pd.DataFrame([{
                    'zone_id': 'VENUE',
                    'density': venue_density,
                    'velocity_avg': 0.0,
                    'turbulence': 0.5,
                    'pressure': venue_density * 0.5
                }])
                df = pd.concat([df, venue_row], ignore_index=True)

        if df.empty: return jsonify({"status": "waiting"})

        X = df[['density', 'velocity_avg', 'turbulence', 'pressure']]
        
        # XGBoost REGRESSION Prediction (Returns score 0.0 to 1.0 directly)
        if models['xgb']:
            df['risk_score'] = models['xgb'].predict(X) 
            if np.random.rand() < 0.1: generate_shap_plot(models['xgb'], X)
            
        # LightGBM REGRESSION Prediction
        if models['lgb']:
            df['risk_score_lgb'] = models['lgb'].predict(X)

        # Clip scores to be safe (0% to 100%)
        df['risk_score'] = df['risk_score'].clip(0, 1)
        df['risk_score_lgb'] = df['risk_score_lgb'].clip(0, 1)

        # Human-readable explanation based on crowd physics
        def get_explanation(r):
            if r['density'] > 4.0:
                return "[CRITICAL] Too many people packed — stampede risk"
            elif r['density'] > 2.0 and r['turbulence'] > 1.0:
                return "[WARNING] Crowded with chaotic movement"
            elif r['density'] > 2.0:
                return "[CAUTION] Getting crowded — monitor closely"
            elif r['turbulence'] > 1.0:
                return "[CAUTION] People moving unpredictably"
            elif r['velocity_avg'] < 0.2 and r['density'] > 1.5:
                return "[WARNING] Crowd slowed and stopped — possible blockage"
            else:
                return "[OK] Crowd moving normally — no concern"

        df['explanation'] = df.apply(get_explanation, axis=1)
        
        latest_inference = df.to_dict(orient='records')
        # Update zone history buffer (last 10 steps per zone)
        global latest_recommendations, latest_gates
        latest_gates = request.json.get('gates', [])

        for record in latest_inference:
            zid = record.get('zone_id')
            if not zid:
                continue
            if zid not in zone_history:
                zone_history[zid] = []
            zone_history[zid].append({
                'density':      record.get('density', 0),
                'velocity_avg': record.get('velocity_avg', 0),
                'turbulence':   record.get('turbulence', 0),
                'pressure':     record.get('pressure', 0),
                'risk_score':   record.get('risk_score', 0)
            })
            if len(zone_history[zid]) > 10:
                zone_history[zid].pop(0)  # Keep only last 10 steps

        latest_barricades = request.json.get('barricades', [])
        latest_recommendations = compute_recommendations(zone_history, latest_inference, latest_gates, latest_barricades)
        # Update peak zones — keep worst-ever risk seen per zone
        for record in latest_inference:
            zid = record.get('zone_id')
            if zid and record.get('risk_score', 0) > peak_zones.get(zid, {}).get('risk_score', 0):
                peak_zones[zid] = record
        # Track timeline — record peak risk each second
        # Track timeline — use simulation time not system clock
        if not df.empty and 'risk_score' in df.columns:
            peak_row = df.loc[df['risk_score'].idxmax()]
            sim_time = request.json.get('simTime', '00:00:00')
            risk_timeline.append({
                "time": sim_time,
                "max_risk": round(float(peak_row['risk_score']), 3),
                "top_zone": str(peak_row['zone_id'])
            })
            # Keep only last 60 seconds of history
            if len(risk_timeline) > 60:
                risk_timeline.pop(0)

        return jsonify({"status": "ok"})
    except Exception as e:
        print(e)
        return jsonify({"error": str(e)}), 500

@app.route('/dashboard-data', methods=['GET'])
def dashboard_data():
    return jsonify({
        "metrics": {
            "xgb": {"precision": 0.98, "recall": 0.99, "f1": 0.98},
            "lgb": {"precision": 0.97, "recall": 0.98, "f1": 0.98}
        },
        "zones": latest_inference,
        "model_status": "Online (Regression)",
        "shap_plot": latest_shap_plot,
        "risk_timeline": risk_timeline,
        "recommendations": latest_recommendations   # NEW
    })

@app.route('/reset', methods=['POST'])
def reset_data():
    global latest_inference, risk_timeline, latest_shap_plot, peak_zones
    global zone_history, latest_recommendations, latest_gates
    latest_inference = []
    risk_timeline = []
    latest_shap_plot = None
    peak_zones.clear()
    zone_history.clear()
    latest_recommendations = []
    latest_gates = []
    return jsonify({"status": "reset ok"})

@app.route('/export-pdf', methods=['GET'])
def export_pdf():
    try:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)

        styles = getSampleStyleSheet()
        story = []

        # ── Title ──────────────────────────────────────────────
        title_style = ParagraphStyle('title', fontSize=20, textColor=colors.HexColor('#66fcf1'),
                                     spaceAfter=6, fontName='Helvetica-Bold')
        sub_style   = ParagraphStyle('sub',   fontSize=10, textColor=colors.HexColor('#888888'),
                                     spaceAfter=20)
        body_style  = ParagraphStyle('body',  fontSize=10, textColor=colors.black, spaceAfter=8)

        story.append(Paragraph("CrowdSafe Engineer — AI Safety Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Model: XGBoost + LightGBM Regression", sub_style))
        story.append(Spacer(1, 0.3*cm))

        # ── Summary Stats ──────────────────────────────────────
        story.append(Paragraph("Simulation Summary", styles['Heading2']))

        # Use peak_zones for accurate whole-simulation stats
        all_zones = list(peak_zones.values()) if peak_zones else latest_inference
        total_zones   = len(all_zones)
        high_risk     = sum(1 for z in all_zones if z.get('risk_score', 0) > 0.7)
        medium_risk   = sum(1 for z in all_zones if 0.4 < z.get('risk_score', 0) <= 0.7)
        peak_timeline = max((t['max_risk'] for t in risk_timeline), default=0)
        peak_time     = next((t['time'] for t in risk_timeline
                              if t['max_risk'] == peak_timeline), 'N/A')
        peak_zone_tl  = next((t['top_zone'] for t in risk_timeline
                              if t['max_risk'] == peak_timeline), 'N/A')

        summary_data = [
            ['Metric', 'Value'],
            ['Total Zones Monitored',       str(total_zones)],
            ['High Risk Zones (>70%)',       str(high_risk)],
            ['Medium Risk Zones (40–70%)',   str(medium_risk)],
            ['Peak Risk Score (Timeline)',   f"{round(peak_timeline*100)}%"],
            ['Peak Risk Sim Time',           peak_time],
            ['Peak Risk Zone',               peak_zone_tl],
        ]

        t = Table(summary_data, colWidths=[9*cm, 7*cm])
        t.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#1f2833')),
            ('TEXTCOLOR',   (0,0), (-1,0), colors.HexColor('#66fcf1')),
            ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',    (0,0), (-1,-1), 10),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f5f5f5'), colors.white]),
            ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
            ('PADDING',     (0,0), (-1,-1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.5*cm))

        # ── Top Risk Zones Table ───────────────────────────────
        story.append(Paragraph("Top Risk Zones", styles['Heading2']))

        sorted_zones = sorted(all_zones, key=lambda z: z.get('risk_score', 0), reverse=True)[:10]
        zone_data = [['Zone ID', 'Density', 'Risk (XGB)', 'Risk (LGBM)', 'AI Reasoning']]
        for z in sorted_zones:
            r = z.get('risk_score', 0)
            zone_data.append([
                str(z.get('zone_id', '')),
                str(round(z.get('density', 0), 2)),
                f"{round(r*100)}%",
                f"{round(z.get('risk_score_lgb', 0)*100)}%",
                str(z.get('explanation', ''))[:55]
            ])

        zt = Table(zone_data, colWidths=[2.5*cm, 2.5*cm, 2.5*cm, 2.5*cm, 6.5*cm])
        zt.setStyle(TableStyle([
            ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#1f2833')),
            ('TEXTCOLOR',   (0,0), (-1,0), colors.HexColor('#66fcf1')),
            ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',    (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f5f5f5'), colors.white]),
            ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#cccccc')),
            ('PADDING',     (0,0), (-1,-1), 5),
        ]))
        story.append(zt)
        story.append(Spacer(1, 0.5*cm))

        # ── SHAP Plot ──────────────────────────────────────────
        if latest_shap_plot:
            story.append(Paragraph("Feature Importance (SHAP)", styles['Heading2']))
            story.append(Paragraph("Shows which crowd physics factors contributed most to the risk predictions.", body_style))
            shap_bytes = base64.b64decode(latest_shap_plot)
            shap_buf = io.BytesIO(shap_bytes)
            story.append(RLImage(shap_buf, width=12*cm, height=7*cm))
            story.append(Spacer(1, 0.5*cm))

        # ── Risk Timeline Plot ─────────────────────────────────
        if risk_timeline:
            story.append(Paragraph("Risk Timeline", styles['Heading2']))
            story.append(Paragraph("Peak zone risk score tracked every second throughout the simulation.", body_style))

            fig, ax = plt.subplots(figsize=(10, 3))
            fig.patch.set_facecolor('white')
            ax.set_facecolor('#f9f9f9')
            times  = [t['time'] for t in risk_timeline]
            values = [round(t['max_risk']*100) for t in risk_timeline]
            # NEW — uses index for plotting, maps labels correctly:
            x_idx = list(range(len(values)))
            ax.plot(x_idx, values, color='#e91e8c', linewidth=2)
            ax.fill_between(x_idx, values, alpha=0.15, color='#e91e8c')
            tick_step = max(1, len(times) // 8)
            tick_positions = list(range(0, len(times), tick_step))
            ax.set_xticks(tick_positions)
            ax.set_xticklabels([times[i] for i in tick_positions], rotation=30, fontsize=7)
            ax.set_ylabel('Risk %')
            ax.set_ylim(0, 100)
            ax.grid(True, alpha=0.3)
            ax.set_title('Peak Zone Risk Over Simulation Time')
            plt.tight_layout()

            tl_buf = io.BytesIO()
            plt.savefig(tl_buf, format='png', bbox_inches='tight', facecolor='white')
            tl_buf.seek(0)
            plt.close()
            story.append(RLImage(tl_buf, width=15*cm, height=5*cm))
            story.append(Spacer(1, 0.5*cm))

        # ── Recommendations ────────────────────────────────────
        story.append(Paragraph("Safety Recommendations", styles['Heading2']))
        recs = []
        if high_risk > 0:
            recs.append(f"[CRITICAL] {high_risk} zone(s) exceeded 70% risk — immediate crowd dispersal advised.")
        if peak_timeline > 0.7:
            recs.append(f"[WARNING] Peak risk of {round(peak_timeline*100)}% at sim time {peak_time} in zone {peak_zone_tl}.")
        if medium_risk > 3:
            recs.append(f"[CAUTION] {medium_risk} zones in medium risk range — consider opening additional exits.")
        if not recs:
            recs.append("[OK] Simulation completed within safe parameters. No critical zones detected.")

        for rec in recs:
            story.append(Paragraph(rec, body_style))

        # ── Build PDF ──────────────────────────────────────────
        doc.build(story)
        buf.seek(0)
        return send_file(buf, mimetype='application/pdf',
                         as_attachment=True,
                         download_name=f"crowdsafe_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")

    except Exception as e:
        print(e)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    load_models()
    app.run(port=5000)