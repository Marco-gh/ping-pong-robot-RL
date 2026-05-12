#!/bin/bash

# ==========================================
# Funzione di chiusura sicura
# ==========================================
cleanup() {
    echo ""
    echo "=========================================="
    echo "🛑 Chiusura dell'interfaccia e pulizia..."
    echo "=========================================="

    pkill -9 -f "gz-server|gz-sim|ruby" 2>/dev/null
    pkill -9 -f "parameter_bridge|simulation_manager|rl_agent" 2>/dev/null
    pkill -9 -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null
    pkill -9 -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null

    ros2 daemon stop 2>/dev/null

    echo "✅ Tutti i processi di simulazione sono stati terminati con successo."
    exit 0
}

trap cleanup SIGINT SIGTERM

# ==========================================
# Esecuzione principale
# ==========================================
clear

echo "=========================================="
echo "🧹 1. Pulizia iniziale dei processi..."
echo "=========================================="

pkill -9 -f "gz-server|gz-sim|ruby|parameter_bridge|simulation_manager|rl_agent|python3 src/pp_proj" 2>/dev/null
pkill -9 -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null

echo "⏳ Attesa di 2 secondi per liberare le porte di rete..."
sleep 2

echo ""
echo "=========================================="
echo "🔨 2. Build del Workspace..."
echo "=========================================="

cd ~/ping-pong-robot-RL || {
    echo "❌ Errore: cartella ping-pong-robot-RL non trovata!"
    exit 1
}

source /opt/ros/jazzy/setup.bash

colcon build --packages-select pp_proj --symlink-install

echo ""
echo "=========================================="
echo "🔌 3. Setup ambiente..."
echo "=========================================="

source install/setup.bash
source venv/bin/activate

echo ""
echo "=========================================="
echo "🚀 4. Avvio Gazebo + SimulationManager..."
echo "=========================================="

ros2 launch pp_proj sim.launch.py &
LAUNCH_PID=$!

echo "⏳ Attendo che SimulationManager esponga i service..."

until ros2 service list | grep -q "/simulation_manager/reset_episode"; do
    sleep 1
done

until ros2 service list | grep -q "/simulation_manager/start_episode"; do
    sleep 1
done

echo "✅ SimulationManager pronto."

echo ""
echo "=========================================="
echo "🤖 5. Avvio agente RL..."
echo "=========================================="

python3 src/pp_proj/pp_proj/rl_agent/main.py

cleanup
