import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# --- 1. CONFIGURATION AND CONSTANTS (Phase I) ---

# Define the states of the crop health for the Cellular Automata
# 0: Healthy, 1: Early Infection, 2: Advanced Infection, 3: Dead/Removed
CROP_STATES = {
    0: 'Healthy',
    1: 'Early Infection',
    2: 'Advanced Infection',
    3: 'Dead/Removed'
}

# Define colors for visualization (Matplotlib)
STATE_COLORS = {
    0: 'green',     # Healthy
    1: 'yellow',    # Early Infection
    2: 'red',       # Advanced Infection
    3: 'brown'      # Dead/Removed
}

# Simulation parameters
FIELD_SIZE = (50, 50) # The 2D grid size
MAX_DAYS = 30
NEIGHBORHOOD = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)] # Moore neighborhood

# --- 2. SIMULATED AI/ML FUNCTIONS (Phase II/III Outcome) ---

def predict_spread_probability(temp, humidity):
    """
    Simulates the output of the Spread Prediction Model (Random Forest).
    This function calculates the probability of new infection based on weather.
    
    Rule-based simulation: High humidity (>= 80) and moderate temp (18-28C)
    significantly increase the spread risk (common for fungal diseases like Late Blight).
    
    Args:
        temp (float): Average daily temperature (C).
        humidity (float): Average daily humidity (%).
        
    Returns:
        float: The probability of disease transmission to a healthy neighbor (0.0 to 1.0).
    """
    base_prob = 0.05 # Baseline infection chance
    
    # Humidity factor
    if humidity >= 80:
        base_prob += 0.25
    elif humidity >= 60:
        base_prob += 0.10
        
    # Temperature factor (optimal range 18-28C)
    if 18 <= temp <= 28:
        base_prob += 0.20
    elif 10 <= temp < 18 or 28 < temp <= 35:
        base_prob += 0.05
    
    # Cap the probability
    return min(0.9, base_prob)

def simulate_cnn_classification(current_state, spread_prob):
    """
    Simulates the Disease Progression Model (CNN Classifier output).
    Determines how an infected plant progresses or if a healthy plant gets infected.
    
    Args:
        current_state (int): The current state of the plant (0, 1, 2, 3).
        spread_prob (float): The calculated probability of spread for the day.
        
    Returns:
        int: The next state of the plant.
    """
    # Progression: Infected plants move to the next stage over time
    if current_state == 1: # Early Infection -> Advanced
        if np.random.rand() < 0.2: # 20% chance of progression each day
            return 2
    elif current_state == 2: # Advanced Infection -> Dead
        if np.random.rand() < 0.1: # 10% chance of progression each day
            return 3
    
    # Death/Removal: Dead state is terminal
    if current_state == 3:
        return 3
        
    return current_state

# --- 3. CORE SIMULATION ENGINE (Phase IV) ---

def initialize_field(size, initial_infection_percent):
    """Initializes the farm grid with healthy plants and a few random initial infections."""
    field = np.zeros(size, dtype=int)
    
    # Calculate number of plants to initially infect
    num_plants = size[0] * size[1]
    num_initial_infected = int(num_plants * initial_infection_percent / 100)
    
    # Randomly select coordinates for initial infection
    flat_indices = np.random.choice(num_plants, num_initial_infected, replace=False)
    row_indices, col_indices = np.unravel_index(flat_indices, size)
    
    # Set initial infected plants to 'Early Infection' (State 1)
    field[row_indices, col_indices] = 1
    
    return field

def apply_intervention(field, intervention_type):
    """
    Simulates the effect of user intervention.
    
    Args:
        field (np.array): The current state of the farm grid.
        intervention_type (str): 'Fungicide' or 'Culling'.
        
    Returns:
        np.array: The updated field after intervention.
    """
    new_field = np.copy(field)
    
    if intervention_type == 'Fungicide':
        # Fungicide: Reduces the chance of progression (State 1 -> 2) and spread
        # We handle the spread reduction in the update_field function.
        # Here, we model recovery: 5% chance for Early Infection to revert to Healthy.
        early_infected = (new_field == 1)
        recovery_mask = np.random.rand(*new_field.shape) < 0.05
        new_field[early_infected & recovery_mask] = 0
        st.info("Fungicide applied: Early infected plants have a chance to recover.")
        
    elif intervention_type == 'Culling':
        # Culling: Instantly removes Advanced Infected plants (State 2 -> State 3)
        # This prevents them from spreading further.
        new_field[new_field == 2] = 3
        st.info("Culling applied: Advanced infected plants have been removed.")
        
    return new_field

def update_field(field, temp, humidity, intervention_active, intervention_type='None'):
    """
    The main time-step function for the Cellular Automata simulation.
    
    Args:
        field (np.array): Current 2D grid state.
        temp (float): Daily temperature.
        humidity (float): Daily humidity.
        intervention_active (bool): True if intervention is applied today.
        intervention_type (str): Type of intervention.
        
    Returns:
        tuple: (new_field, metrics)
    """
    new_field = np.copy(field)
    
    # 1. Calculate base spread probability using the simulated AI model
    spread_prob = predict_spread_probability(temp, humidity)
    
    # Adjust spread probability if fungicide intervention is active
    if intervention_active and intervention_type == 'Fungicide':
        spread_prob *= 0.25 # Fungicide significantly reduces spread probability (75% effective)

    # Apply Culling intervention before disease spread calculation
    if intervention_active and intervention_type == 'Culling':
        new_field = apply_intervention(new_field, 'Culling')
        
    rows, cols = field.shape
    
    for r in range(rows):
        for c in range(cols):
            current_state = field[r, c]
            
            # --- Progression (State 1 -> 2 -> 3) ---
            
            # If fungicide is active, apply recovery logic here too
            if intervention_active and intervention_type == 'Fungicide':
                new_field[r, c] = apply_intervention(new_field, 'Fungicide')[r, c]
            
            # Progress plant health state
            new_field[r, c] = simulate_cnn_classification(current_state, spread_prob)
            
            # --- Spread (Infection of Neighbors) ---
            
            # Only currently infected (State 1 or 2) plants can spread the disease
            if current_state in [1, 2]:
                for dr, dc in NEIGHBORHOOD:
                    nr, nc = r + dr, c + dc
                    
                    # Check boundary conditions
                    if 0 <= nr < rows and 0 <= nc < cols:
                        neighbor_state = field[nr, nc]
                        
                        # Only spread to a healthy neighbor
                        if neighbor_state == 0:
                            if np.random.rand() < spread_prob:
                                new_field[nr, nc] = 1 # Neighbor becomes 'Early Infection'

    # --- Metrics Calculation ---
    counts = np.bincount(new_field.flatten(), minlength=len(CROP_STATES))
    total_plants = rows * cols
    
    metrics = {
        'Healthy': counts[0],
        'Early Infection': counts[1],
        'Advanced Infection': counts[2],
        'Dead/Removed': counts[3],
        'Total Infected': counts[1] + counts[2],
        'Infected Percentage': (counts[1] + counts[2]) / total_plants * 100,
        'Predicted Yield Loss': (counts[2] + counts[3]) / total_plants * 100 # Advanced/Dead plants are considered lost yield
    }
    
    return new_field, metrics

# --- 4. STREAMLIT FRONTEND (Phase V) ---

def plot_field(field, day):
    """Plots the current state of the 2D field grid."""
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Map numerical states to colors
    cmap = plt.cm.get_cmap('tab10', len(CROP_STATES))
    
    # Create a boundary mask for clearer visualization
    boundaries = np.zeros(field.shape)
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            # Check if any neighbor is different state (i.e., a disease front)
            is_boundary = False
            for dr, dc in NEIGHBORHOOD:
                nr, nc = i + dr, j + dc
                if 0 <= nr < field.shape[0] and 0 <= nc < field.shape[1]:
                    if field[i, j] != field[nr, nc]:
                        is_boundary = True
                        break
            if is_boundary:
                boundaries[i, j] = 1
                
    # Use imshow to display the field grid
    im = ax.imshow(field, cmap=plt.matplotlib.colors.ListedColormap([STATE_COLORS[i] for i in range(len(CROP_STATES))]), vmin=0, vmax=len(CROP_STATES) - 1)
    
    # Draw boundaries for contrast
    ax.imshow(boundaries, cmap='binary', alpha=0.3)
    
    ax.set_title(f"Field State Visualization - Day {day}", fontsize=14)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Create a custom legend
    patches = [plt.matplotlib.patches.Patch(color=STATE_COLORS[i], label=CROP_STATES[i]) for i in range(len(CROP_STATES))]
    ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    return fig

def plot_metrics(history):
    """Plots the time-series infection and loss metrics."""
    df = pd.DataFrame(history)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Plot Total Infected Percentage
    ax.plot(df['Day'], df['Infected Percentage'], label='% Infected (Early + Advanced)', color='red', marker='o')
    # Plot Predicted Yield Loss
    ax.plot(df['Day'], df['Predicted Yield Loss'], label='% Yield Loss (Advanced + Dead)', color='brown', linestyle='--', marker='x')

    ax.set_xlabel("Time (Day)", fontsize=12)
    ax.set_ylabel("Percentage (%)", fontsize=12)
    ax.set_title("Disease Progression and Predicted Yield Loss Over Time", fontsize=14)
    ax.legend()
    ax.grid(True)
    return fig


def app():
    """Main Streamlit application function."""
    st.set_page_config(layout="wide", page_title="AI Crop Disease Simulator")

    st.title("🌱 Smart Crop Disease Spread Simulation with Generative AI Logic")

    # --- Session State Initialization ---
    if 'field' not in st.session_state:
        st.session_state.field = initialize_field(FIELD_SIZE, 0.5)
        st.session_state.day = 0
        st.session_state.history = []
        st.session_state.is_running = False

    # --- SIDEBAR: Controls (Frontend Input) ---
    with st.sidebar:
        st.header("Simulation Controls (Phase I Inputs)")
        
        # Reset Button
        if st.button("RESET SIMULATION"):
            st.session_state.field = initialize_field(FIELD_SIZE, st.session_state.initial_infection_percent)
            st.session_state.day = 0
            st.session_state.history = []
            st.session_state.is_running = False
            st.rerun()
            
        st.markdown("---")
        
        # Initial Setup
        st.subheader("Field Initialization")
        initial_infection = st.slider("Initial Infected %", 0.1, 5.0, 0.5, 0.1)
        st.session_state.initial_infection_percent = initial_infection
        
        # Weather Parameters (Simulated Environmental Data)
        st.subheader("Environmental Inputs (Day-Specific)")
        temp = st.slider("Average Temperature (°C)", 10.0, 35.0, 22.0, 0.5)
        humidity = st.slider("Average Humidity (%)", 40, 100, 85, 1)
        
        st.markdown("---")

        # Intervention Module (Phase V Input)
        st.subheader("Intervention Analysis")
        intervention_day = st.number_input("Day to Intervene", 1, MAX_DAYS, value=15)
        intervention_type = st.selectbox("Management Strategy", ['None', 'Fungicide', 'Culling'])
        
        st.markdown("---")

        # Simulation Step Control
        if st.session_state.day < MAX_DAYS:
            col_start, col_step = st.columns(2)
            with col_start:
                if st.button("Start/Resume Simulation"):
                    st.session_state.is_running = True
            with col_step:
                if st.button("Advance 1 Day (Step)"):
                    st.session_state.is_running = False
                    st.session_state.day += 1
        else:
            st.warning(f"Simulation ended after {MAX_DAYS} days.")
            st.session_state.is_running = False

    # --- MAIN CONTENT AREA ---

    # Split screen for visualization and metrics
    col_vis, col_data = st.columns([1.5, 1])

    with col_data:
        st.subheader(f"Day {st.session_state.day} Metrics (Model Output)")
        
        # Display current spread probability (Simulated AI Output)
        current_spread_prob = predict_spread_probability(temp, humidity)
        st.metric(label="Calculated Base Spread Probability", value=f"{current_spread_prob*100:.1f} %")
        
        # Display current field counts
        if st.session_state.history:
            current_metrics = st.session_state.history[-1]
            st.metric("Total Infected Plants", f"{current_metrics['Total Infected']} / {FIELD_SIZE[0]*FIELD_SIZE[1]}")
            st.metric("Infected Field Area (%)", f"{current_metrics['Infected Percentage']:.2f} %")
            st.metric("Predicted Yield Loss (%)", f"{current_metrics['Predicted Yield Loss']:.2f} %")
        else:
             st.info("Press 'Start Simulation' or 'Advance 1 Day' to begin.")

    with col_vis:
        st.subheader("Simulation Field Visualization")
        
        # Plot the current field state
        fig = plot_field(st.session_state.field, st.session_state.day)
        st.pyplot(fig)
        
    # --- AUTOMATIC STEPPING LOGIC ---

    if st.session_state.is_running and st.session_state.day < MAX_DAYS:
        
        # Check for intervention
        intervention_active = (st.session_state.day == intervention_day) and (intervention_type != 'None')
        
        # Run the core simulation step
        new_field, metrics = update_field(
            field=st.session_state.field,
            temp=temp, 
            humidity=humidity,
            intervention_active=intervention_active,
            intervention_type=intervention_type
        )
        
        # Update session state
        st.session_state.field = new_field
        metrics['Day'] = st.session_state.day
        st.session_state.history.append(metrics)
        st.session_state.day += 1





        
        # Re-run the app to update the visualization
        st.rerun()

    # --- FINAL METRICS PLOT (After the simulation is run) ---

    st.markdown("---")
    st.header("Simulation History Analysis")
    
    if st.session_state.history:
        fig_metrics = plot_metrics(st.session_state.history)
        st.pyplot(fig_metrics)
    else:
        st.info("Simulation history will appear here once the simulation starts running.")


if __name__ == "__main__":
    app()