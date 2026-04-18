# File: backend/diffusion_model.py
"""
Tabular Diffusion Model (TabDDPM-inspired) for SynData Guard.
A simplified denoising diffusion probabilistic model adapted for tabular data.
Uses an MLP denoiser and Gaussian noise schedule for forward/reverse diffusion.

REFACTORED: Cosine noise schedule, wider MLP (256), LR decay, loss tracking, MinMaxScaler.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class TabularDiffusion:
    """
    Simplified Tabular DDPM using numpy.
    - Forward process: progressively adds Gaussian noise over T steps
    - Reverse process: MLP-based denoiser learns to remove noise
    - Uses cosine noise schedule for better gradient flow
    - Works entirely with numpy for portability (no PyTorch required)
    """

    def __init__(self, n_steps=100, hidden_dim=256, learning_rate=0.005, n_epochs=200):
        self.n_steps = n_steps
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        self.initial_lr = learning_rate
        self.n_epochs = n_epochs

        # Cosine noise schedule (better than linear for tabular data)
        self.alpha_cumprod = self._cosine_schedule(n_steps)
        self.alphas = np.zeros(n_steps)
        self.alphas[0] = self.alpha_cumprod[0]
        for i in range(1, n_steps):
            self.alphas[i] = self.alpha_cumprod[i] / self.alpha_cumprod[i - 1]
        self.betas = 1.0 - self.alphas

        self.scaler = MinMaxScaler()  # MinMaxScaler for [0,1] range
        self.label_encoders = {}
        self.numeric_cols = []
        self.categorical_cols = []
        self.original_dtypes = {}
        self.weights = {}
        self.is_fitted = False
        self.loss_history = []

    @staticmethod
    def _cosine_schedule(n_steps, s=0.008):
        """Cosine noise schedule — smoother than linear, better for tabular data."""
        steps = np.arange(n_steps + 1, dtype=np.float64)
        f = np.cos(((steps / n_steps) + s) / (1 + s) * (np.pi / 2)) ** 2
        alpha_cumprod = f / f[0]
        return alpha_cumprod[:n_steps]

    def _encode_data(self, df: pd.DataFrame) -> np.ndarray:
        """Encode mixed-type DataFrame to numeric numpy array."""
        df_encoded = df.copy()

        for col in df.columns:
            self.original_dtypes[col] = df[col].dtype
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                self.categorical_cols.append(col)
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                self.numeric_cols.append(col)

        df_encoded = df_encoded.fillna(0)
        data = df_encoded.values.astype(np.float64)
        data = self.scaler.fit_transform(data)
        return data

    def _decode_data(self, data: np.ndarray, columns) -> pd.DataFrame:
        """Decode numeric array back to mixed-type DataFrame."""
        # Replace NaN/inf before inverse transform
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0)
        data = self.scaler.inverse_transform(data)
        df = pd.DataFrame(data, columns=columns)

        for col in columns:
            # Replace any remaining NaN/inf after inverse transform
            df[col] = df[col].fillna(0)
            df[col] = df[col].replace([np.inf, -np.inf], 0)

            if col in self.label_encoders:
                le = self.label_encoders[col]
                df[col] = df[col].round().astype(int)
                df[col] = df[col].clip(0, len(le.classes_) - 1)
                df[col] = le.inverse_transform(df[col])
            elif col in self.numeric_cols:
                if self.original_dtypes.get(col) in [np.int64, np.int32, np.int16]:
                    df[col] = df[col].round().astype(int)

        return df

    def _forward_diffusion(self, x0, t):
        """Add noise at step t: x_t = sqrt(alpha_cumprod_t) * x0 + sqrt(1 - alpha_cumprod_t) * noise"""
        noise = np.random.randn(*x0.shape)
        sqrt_alpha = np.sqrt(self.alpha_cumprod[t])
        sqrt_one_minus_alpha = np.sqrt(1.0 - self.alpha_cumprod[t])
        x_t = sqrt_alpha * x0 + sqrt_one_minus_alpha * noise
        return x_t, noise

    def _init_mlp(self, input_dim):
        """Initialize a 3-layer MLP with He initialization."""
        total_input = input_dim + 1  # +1 for timestep embedding

        self.weights = {
            'W1': np.random.randn(total_input, self.hidden_dim) * np.sqrt(2.0 / total_input),
            'b1': np.zeros(self.hidden_dim),
            'W2': np.random.randn(self.hidden_dim, self.hidden_dim) * np.sqrt(2.0 / self.hidden_dim),
            'b2': np.zeros(self.hidden_dim),
            'W3': np.random.randn(self.hidden_dim, self.hidden_dim // 2) * np.sqrt(2.0 / self.hidden_dim),
            'b3': np.zeros(self.hidden_dim // 2),
            'W4': np.random.randn(self.hidden_dim // 2, input_dim) * np.sqrt(2.0 / (self.hidden_dim // 2)),
            'b4': np.zeros(input_dim)
        }

    def _forward_mlp(self, x_t, t_norm):
        """Forward pass through the MLP denoiser."""
        t_embed = np.full((x_t.shape[0], 1), t_norm)
        inp = np.concatenate([x_t, t_embed], axis=1)

        # Layer 1
        h1 = inp @ self.weights['W1'] + self.weights['b1']
        h1 = np.maximum(h1, 0.01 * h1)  # LeakyReLU

        # Layer 2
        h2 = h1 @ self.weights['W2'] + self.weights['b2']
        h2 = np.maximum(h2, 0.01 * h2)  # LeakyReLU

        # Layer 3
        h3 = h2 @ self.weights['W3'] + self.weights['b3']
        h3 = np.maximum(h3, 0.01 * h3)  # LeakyReLU

        # Output
        out = h3 @ self.weights['W4'] + self.weights['b4']

        return out, (inp, h1, h2, h3)

    def _backward_mlp(self, pred_noise, true_noise, cache):
        """Backward pass — compute gradients and update weights."""
        inp, h1, h2, h3 = cache
        batch_size = inp.shape[0]

        # Loss gradient (MSE)
        d_out = 2.0 * (pred_noise - true_noise) / batch_size

        # Layer 4 gradients
        dW4 = h3.T @ d_out
        db4 = d_out.sum(axis=0)
        d_h3 = d_out @ self.weights['W4'].T
        d_h3[h3 <= 0] *= 0.01  # LeakyReLU backward

        # Layer 3 gradients
        dW3 = h2.T @ d_h3
        db3 = d_h3.sum(axis=0)
        d_h2 = d_h3 @ self.weights['W3'].T
        d_h2[h2 <= 0] *= 0.01

        # Layer 2 gradients
        dW2 = h1.T @ d_h2
        db2 = d_h2.sum(axis=0)
        d_h1 = d_h2 @ self.weights['W2'].T
        d_h1[h1 <= 0] *= 0.01

        # Layer 1 gradients
        dW1 = inp.T @ d_h1
        db1 = d_h1.sum(axis=0)

        # Gradient clipping
        for grad in [dW1, dW2, dW3, dW4]:
            np.clip(grad, -1.0, 1.0, out=grad)

        # Update weights (SGD with current learning rate)
        lr = self.lr
        self.weights['W1'] -= lr * dW1
        self.weights['b1'] -= lr * db1
        self.weights['W2'] -= lr * dW2
        self.weights['b2'] -= lr * db2
        self.weights['W3'] -= lr * dW3
        self.weights['b3'] -= lr * db3
        self.weights['W4'] -= lr * dW4
        self.weights['b4'] -= lr * db4

    def fit(self, df: pd.DataFrame):
        """Train the diffusion model on the dataset."""
        logger.info("TabularDiffusion: Encoding data...")
        self.columns = list(df.columns)
        data = self._encode_data(df)
        n_samples, n_features = data.shape

        logger.info(f"TabularDiffusion: Training on {n_samples} samples, {n_features} features, {self.n_epochs} epochs...")
        self._init_mlp(n_features)

        self.loss_history = []

        for epoch in range(self.n_epochs):
            # Learning rate decay (cosine annealing)
            self.lr = self.initial_lr * (0.5 * (1 + np.cos(np.pi * epoch / self.n_epochs)))

            # Random timestep
            t = np.random.randint(0, self.n_steps)
            t_norm = t / self.n_steps

            # Forward diffusion
            x_t, noise = self._forward_diffusion(data, t)

            # Predict noise
            pred_noise, cache = self._forward_mlp(x_t, t_norm)

            # Compute loss
            loss = np.mean((pred_noise - noise) ** 2)
            self.loss_history.append(loss)

            # Backward pass
            self._backward_mlp(pred_noise, noise, cache)

            if (epoch + 1) % 50 == 0:
                avg_recent_loss = np.mean(self.loss_history[-50:])
                logger.info(f"TabularDiffusion: Epoch {epoch + 1}/{self.n_epochs}, Loss: {avg_recent_loss:.6f}, LR: {self.lr:.6f}")

        self.is_fitted = True
        logger.info("TabularDiffusion: Training complete.")

    def sample(self, num_rows: int) -> pd.DataFrame:
        """Generate synthetic data by running the reverse diffusion process."""
        if not self.is_fitted:
            raise RuntimeError("Model not trained. Call fit() first.")

        n_features = len(self.columns)

        # Start from pure noise
        x = np.random.randn(num_rows, n_features)

        # Reverse diffusion: denoise step by step
        for t in reversed(range(self.n_steps)):
            t_norm = t / self.n_steps
            pred_noise, _ = self._forward_mlp(x, t_norm)

            # Reverse step
            alpha = self.alphas[t]
            alpha_cum = self.alpha_cumprod[t]
            beta = self.betas[t]

            x = (1.0 / np.sqrt(alpha)) * (x - (beta / np.sqrt(1.0 - alpha_cum)) * pred_noise)

            # Add noise (except at t=0)
            if t > 0:
                noise = np.random.randn(num_rows, n_features) * np.sqrt(beta)
                x += noise

        return self._decode_data(x, self.columns)


def train_diffusion(df: pd.DataFrame, num_rows: int, n_epochs: int = 200,
                    n_steps: int = 100, hidden_dim: int = 256,
                    learning_rate: float = 0.005) -> pd.DataFrame:
    """
    Convenience function: train a TabularDiffusion model and generate synthetic data.
    """
    model = TabularDiffusion(
        n_steps=n_steps,
        hidden_dim=hidden_dim,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
    )
    model.fit(df)
    return model.sample(num_rows)
