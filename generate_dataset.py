import pandas as pd
import numpy as np
import random

NUM_SAMPLES = 20000 # Increased size for better learning
data = []

print(f"Generating {NUM_SAMPLES} Robust Risk Scenarios...")

for _ in range(NUM_SAMPLES):
    # 1. Randomize Density (0 to 10 people/m^2)
    density = np.random.uniform(0, 10.0)
    
    # 2. Assign Physics State based on Density
    if density < 2.0:
        # Free Flow: Fast, Low Turbulence
        velocity = np.random.uniform(1.0, 1.6)
        turbulence = np.random.uniform(0.0, 0.5)
        
    elif density < 4.5:
        # Congestion: Slower, Medium Turbulence
        velocity = np.random.uniform(0.4, 1.0)
        turbulence = np.random.uniform(0.5, 1.5)
        
    else:
        # === CRITICAL ZONES (High Density) ===
        # We simulate TWO types of danger here:
        
        type_of_danger = random.choice(['stampede', 'crush'])
        
        if type_of_danger == 'stampede':
            # 1. STAMPEDE: Chaos, Pushing, Running
            velocity = np.random.uniform(0.2, 0.8)
            turbulence = np.random.uniform(2.0, 5.0) # High Turbulence
            
        else:
            # 2. CRUSH (The Case you asked about): 
            # Static, "Silent" Pressure. NO Turbulence, but High Density.
            velocity = np.random.uniform(0.0, 0.1) # Stopped
            turbulence = np.random.uniform(0.0, 0.5) # ZERO TURBULENCE!
            
            # NOTE: Your previous model failed here. 
            # It saw "Low Turbulence" and thought "Safe".
            # We will now explicitly label this as DEADLY.

    # 3. CALCULATE RISK SCORE (The Ground Truth)
    
    # Base Rule: If Density > 5.0, Risk is AUTOMATICALLY 100%
    if density > 5.0:
        final_score = 1.0
    
    # Warning Rule: If Density is 3.5 - 5.0, Risk is High (80%+)
    elif density > 3.5:
        final_score = 0.8 + (density - 3.5) * 0.1 # Maps 3.5->5.0 to 0.8->0.95
        # Add small penalty for turbulence
        final_score += (turbulence / 10.0)
        
    # Safe Rule: Low Density
    else:
        final_score = (density / 7.0) # Linear increase 0.0 -> 0.5
        if turbulence > 1.0: final_score += 0.2 # Penalty for chaos in open space

    # 4. Final Cleanup
    final_score = max(0.0, min(1.0, final_score))
    
    # Pressure Calc
    pressure = density * (turbulence + 0.5) # Add base pressure even if turb is 0

    data.append({
        "density": round(density, 2),
        "velocity_avg": round(velocity, 2),
        "turbulence": round(turbulence, 2),
        "pressure": round(pressure, 2),
        "risk_score": round(final_score, 4)
    })

df = pd.DataFrame(data)
df.to_csv("crowd_risk_robust.csv", index=False)
print("✅ Generated Robust Dataset (Includes 'Silent Crush' scenarios)")
print(df[df['density'] > 6.0].head())