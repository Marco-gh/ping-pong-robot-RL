def add_joint_angle_noise(joint_angles):
    
    noisy_joint_angles = joint_angles.copy()

    """
    # 2. Creiamo il blocco "NOISE" del tuo schema
    # L'Ornstein-Uhlenbeck (OU) è il rumore standard raccomandato per DDPG in robotica.
    # A differenza del rumore casuale puro, l'OU crea variazioni "fluide" nel tempo,
    # perfette per i motori fisici (evita che il braccio vibri a scatti distruggendosi).
    action_noise = OrnsteinUhlenbeckActionNoise(
        mean=np.zeros(n_actions), 
        sigma=float(0.2) * np.ones(n_actions) # L'ampiezza del rumore (da calibrare)
    )
    """

    return noisy_joint_angles