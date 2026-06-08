#!/bin/bash
set -e

LAUNCH_PID=""

# ==========================================
# Funzione di chiusura sicura
# ==========================================
cleanup() {
    echo ""
    echo "=========================================="
    echo "🛑 Chiusura dell'interfaccia e pulizia..."
    echo "=========================================="

    # Evita chiamate multiple della cleanup
    trap - SIGINT SIGTERM EXIT

    # 1. Chiudi gentilmente il launch principale, se esiste
    if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
        echo "⏳ Invio SIGINT a ros2 launch..."
        kill -SIGINT "$LAUNCH_PID" 2>/dev/null || true
        sleep 2
    fi

    # 2. Chiusura gentile dei processi rimasti
    echo "⏳ Chiusura gentile dei processi ROS/Gazebo..."
    pkill -SIGINT -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null || true
    pkill -SIGINT -f "gz sim" 2>/dev/null || true
    pkill -SIGINT -f "ruby /opt/ros/jazzy/opt/gz_tools_vendor/bin/gz" 2>/dev/null || true
    pkill -SIGINT -f "parameter_bridge" 2>/dev/null || true
    pkill -SIGINT -f "simulation_manager" 2>/dev/null || true
    pkill -SIGINT -f "rl_agent" 2>/dev/null || true
    pkill -SIGINT -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null || true

    sleep 2

    # 3. Fallback forzato solo per processi ancora vivi
    echo "🧹 Pulizia finale dei processi rimasti..."
    pkill -SIGKILL -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null || true
    pkill -SIGKILL -f "gz sim" 2>/dev/null || true
    pkill -SIGKILL -f "ruby /opt/ros/jazzy/opt/gz_tools_vendor/bin/gz" 2>/dev/null || true
    pkill -SIGKILL -f "parameter_bridge" 2>/dev/null || true
    pkill -SIGKILL -f "simulation_manager" 2>/dev/null || true
    pkill -SIGKILL -f "rl_agent" 2>/dev/null || true
    pkill -SIGKILL -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null || true

    ros2 daemon stop 2>/dev/null || true

    echo "✅ Tutti i processi di simulazione sono stati terminati."
}

trap cleanup SIGINT SIGTERM EXIT

# ==========================================
# Esecuzione principale
# ==========================================
clear

echo "=========================================="
echo "🧹 1. Pulizia iniziale dei processi..."
echo "=========================================="

# Prima chiusura gentile
pkill -SIGINT -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null || true
pkill -SIGINT -f "gz sim" 2>/dev/null || true
pkill -SIGINT -f "ruby /opt/ros/jazzy/opt/gz_tools_vendor/bin/gz" 2>/dev/null || true
pkill -SIGINT -f "parameter_bridge" 2>/dev/null || true
pkill -SIGINT -f "simulation_manager" 2>/dev/null || true
pkill -SIGINT -f "rl_agent" 2>/dev/null || true
pkill -SIGINT -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null || true

sleep 2

# Fallback forzato solo se qualcosa è rimasto appeso
pkill -SIGKILL -f "ros2 launch pp_proj sim.launch.py" 2>/dev/null || true
pkill -SIGKILL -f "gz sim" 2>/dev/null || true
pkill -SIGKILL -f "ruby /opt/ros/jazzy/opt/gz_tools_vendor/bin/gz" 2>/dev/null || true
pkill -SIGKILL -f "parameter_bridge" 2>/dev/null || true
pkill -SIGKILL -f "simulation_manager" 2>/dev/null || true
pkill -SIGKILL -f "rl_agent" 2>/dev/null || true
pkill -SIGKILL -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null || true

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
PROJECT_ROOT="$PWD"

source /opt/ros/jazzy/setup.bash

echo "🧽 Pulizia artefatti ROS/Gazebo generati..."
rm -rf \
    build/pp_proj_interfaces install/pp_proj_interfaces \
    build/pp_proj install/pp_proj \
    build/pp_gazebo_plugins install/pp_gazebo_plugins

colcon build --symlink-install

echo ""
echo "=========================================="
echo "🔌 3. Setup ambiente..."
echo "=========================================="

source install/setup.bash

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
else
    echo "⚠️ venv non trovato: continuo senza virtualenv."
fi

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

echo "✅ SimulationManager pronto."

echo ""
echo "=========================================="
echo "🤖 5. Avvio agente RL..."
echo "=========================================="

# python3 src/pp_proj/pp_proj/rl_agent/main.py
PYTHONPATH="$PWD/src/pp_proj:$PYTHONPATH" \
python3 -m pp_proj.rl_agent.main \
  --model "$PROJECT_ROOT/models_mujoco/sac_joints2/best_model" \
  --action-mode joints \
  --episodes 20 \
  --use-policy \
  "$@"

echo ""
echo "✅ Agente RL terminato."
