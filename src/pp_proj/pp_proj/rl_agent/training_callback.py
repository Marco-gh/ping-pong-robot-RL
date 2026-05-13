import numpy as np
from collections import deque
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm


class TrainingProgressCallback(BaseCallback):
    """
    Barra tqdm con metriche live: reward media, ep_len, critic_loss.
    """

    def __init__(self, total_timesteps: int, smoothing: int = 20):
        super().__init__()
        self._total = total_timesteps
        self._pbar: tqdm | None = None
        self._ep_rewards: deque = deque(maxlen=smoothing)
        self._ep_lengths: deque = deque(maxlen=smoothing)

    def _on_training_start(self) -> None:
        self._pbar = tqdm(
            total=self._total,
            desc='Training',
            unit='step',
            dynamic_ncols=True,
            colour='cyan',
        )

    def _on_step(self) -> bool:
        self._pbar.update(1)

        # ep_info_buffer è popolato da SB3 ad ogni fine episodio
        for info in self.locals.get('infos', []):
            ep = info.get('episode')
            if ep:
                self._ep_rewards.append(ep['r'])
                self._ep_lengths.append(ep['l'])

        postfix = {}
        if self._ep_rewards:
            postfix['rew'] = f'{np.mean(self._ep_rewards):+.1f}'
        if self._ep_lengths:
            postfix['len'] = f'{np.mean(self._ep_lengths):.1f}'

        # critic_loss disponibile nel logger SB3 dopo il primo update
        if hasattr(self.model, 'logger') and self.model.logger.name_to_value:
            cl = self.model.logger.name_to_value.get('train/critic_loss')
            if cl is not None:
                postfix['critic'] = f'{cl:.1f}'

        self._pbar.set_postfix(postfix)
        return True

    def _on_training_end(self) -> None:
        self._pbar.close()