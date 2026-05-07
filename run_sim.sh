#!/bin/bash

# ==========================================
# Funzione di chiusura sicura (Trap)
# ==========================================
cleanup() {
    echo ""
    echo "=========================================="
    echo "🛑 Chiusura dell'interfaccia e pulizia..."
    echo "=========================================="
    # Uccide Gazebo Harmonic
    pkill -9 -f "gz-server|gz-sim|ruby" 2>/dev/null
    # Uccide i nodi ROS 2 e i bridge
    pkill -9 -f "ros2|parameter_bridge|simulation_manager" 2>/dev/null
    # Ferma il demone ROS 2 (selezionabile, ma utile)
    ros2 daemon stop 2>/dev/null
    # Uccide eventuali script RL appesi
    pkill -9 -f "python3 src/pp_proj/pp_proj/rl_agent/main.py" 2>/dev/null
    echo "✅ Tutti i processi di simulazione sono stati terminati con successo."
    exit 0
}

# Intercetta il segnale di interruzione (Ctrl+C) o di terminazione e lancia 'cleanup'
trap cleanup SIGINT SIGTERM

# ==========================================
# Esecuzione principale
# ==========================================
echo "=========================================="
echo "🧹 1. Pulizia iniziale dei processi..."
echo "=========================================="
# Facciamo una pulizia silenziosa all'avvio in caso ci fossero rimasugli precedenti
pkill -9 -f "gz-server|gz-sim|ruby|ros2|parameter_bridge|simulation_manager|python3 src/pp_proj" 2>/dev/null
echo "⏳ Attesa di 2 secondi per liberare le porte di rete..."
sleep 2

echo ""
echo "=========================================="
echo "🔨 2. Build del Workspace..."
echo "=========================================="
cd ~/ping-pong-robot-RL || { echo "❌ Errore: Cartella ping-pong-robot-RL non trovata!"; exit 1; }
colcon build --packages-select pp_proj --symlink-install

echo ""
echo "=========================================="
echo "🔌 3. Setup e Avvio..."
echo "=========================================="
source install/setup.bash
source venv/bin/activate

echo "🚀 Lancio dell'agente RL e di Gazebo! (Premi Ctrl+C per chiudere tutto in sicurezza)"
# Lancia il programma e rimane in ascolto
python3 src/pp_proj/pp_proj/rl_agent/main.py

# Se lo script Python dovesse terminare da solo (es. fine dell'addestramento), 
# invoca comunque la pulizia prima di uscire.
cleanup