"""
Shared utility functions for all plant disease improvement experiments.
Author: Kamal Elsadek
Project: Plant Disease Detection - Improvement Suite
"""

import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# ═══════════════════════════════════════════════════════════════
# 1. REPRODUCIBILITY
# ═══════════════════════════════════════════════════════════════

def set_seeds(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    print(f"✓ Seeds set to {seed}")


def configure_gpu():
    """Configure GPU memory growth."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ {len(gpus)} GPU(s) configured with memory growth")
    else:
        print("⚠ No GPU found — running on CPU")
    return gpus


# ═══════════════════════════════════════════════════════════════
# 2. CBAM ATTENTION MODULE (Improvement 1)
# ═══════════════════════════════════════════════════════════════

class ChannelAttention(layers.Layer):
    """Channel attention sub-module of CBAM."""
    def __init__(self, reduction_ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        channels = input_shape[-1]
        self.shared_dense1 = layers.Dense(channels // self.reduction_ratio,
                                          activation='relu', use_bias=False)
        self.shared_dense2 = layers.Dense(channels, use_bias=False)

    def call(self, x):
        avg_pool = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        max_pool = tf.reduce_max(x, axis=[1, 2], keepdims=True)

        avg_out = self.shared_dense2(self.shared_dense1(avg_pool))
        max_out = self.shared_dense2(self.shared_dense1(max_pool))

        attention = tf.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(layers.Layer):
    """Spatial attention sub-module of CBAM."""
    def __init__(self, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(1, kernel_size, padding='same',
                                  activation='sigmoid', use_bias=False)

    def call(self, x):
        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        attention = self.conv(concat)
        return x * attention


class CBAM(layers.Layer):
    """Convolutional Block Attention Module (Woo et al., 2018).

    Applies channel attention followed by spatial attention.
    Insert after the backbone's output and before the classification head.
    """
    def __init__(self, reduction_ratio=16, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.channel_attention = ChannelAttention(reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def call(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ═══════════════════════════════════════════════════════════════
# 3. COSINE ANNEALING WITH WARM RESTARTS (Improvement 2)
# ═══════════════════════════════════════════════════════════════

class CosineAnnealingWarmRestarts(tf.keras.callbacks.Callback):
    """Cosine Annealing with Warm Restarts (SGDR).

    Args:
        initial_lr: Starting learning rate
        T_0: Number of epochs for the first restart cycle
        T_mult: Factor to increase cycle length after each restart
        min_lr: Minimum learning rate
    """
    def __init__(self, initial_lr=1e-3, T_0=10, T_mult=2, min_lr=1e-7):
        super().__init__()
        self.initial_lr = initial_lr
        self.T_0 = T_0
        self.T_mult = T_mult
        self.min_lr = min_lr
        self.current_epoch = 0
        self.cycle_epoch = 0
        self.cycle_length = T_0

    def on_epoch_begin(self, epoch, logs=None):
        if self.cycle_epoch >= self.cycle_length:
            self.cycle_epoch = 0
            self.cycle_length = int(self.cycle_length * self.T_mult)

        progress = self.cycle_epoch / self.cycle_length
        lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (
            1 + np.cos(np.pi * progress)
        )
        tf.keras.backend.set_value(self.model.optimizer.lr, lr)
        self.cycle_epoch += 1
        self.current_epoch += 1


# ═══════════════════════════════════════════════════════════════
# 4. MIXUP + CUTMIX AUGMENTATION (Improvement 3)
# ═══════════════════════════════════════════════════════════════

def mixup(images, labels, alpha=0.2):
    """Mixup augmentation: creates virtual training examples by linear interpolation.

    Zhang et al. (2018) - Beyond Empirical Risk Minimization.
    """
    batch_size = tf.shape(images)[0]
    # Sample lambda from Beta(alpha, alpha)
    lam = np.random.beta(alpha, alpha)
    # Random permutation
    indices = tf.random.shuffle(tf.range(batch_size))
    mixed_images = lam * images + (1 - lam) * tf.gather(images, indices)
    mixed_labels = lam * labels + (1 - lam) * tf.gather(labels, indices)
    return mixed_images, mixed_labels


def cutmix(images, labels, alpha=0.3):
    """CutMix augmentation: cuts and pastes patches between training images.

    Yun et al. (2019) - Regularization Strategy to Train Strong Classifiers.
    """
    batch_size = tf.shape(images)[0]
    img_h = tf.shape(images)[1]
    img_w = tf.shape(images)[2]

    lam = np.random.beta(alpha, alpha)
    indices = tf.random.shuffle(tf.range(batch_size))

    # Generate random bounding box
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(img_h.numpy() * cut_ratio)
    cut_w = int(img_w.numpy() * cut_ratio)

    cy = np.random.randint(0, img_h.numpy())
    cx = np.random.randint(0, img_w.numpy())

    y1 = np.clip(cy - cut_h // 2, 0, img_h.numpy())
    y2 = np.clip(cy + cut_h // 2, 0, img_h.numpy())
    x1 = np.clip(cx - cut_w // 2, 0, img_w.numpy())
    x2 = np.clip(cx + cut_w // 2, 0, img_w.numpy())

    images_np = images.numpy() if hasattr(images, 'numpy') else np.array(images)
    shuffled = tf.gather(images, indices).numpy()
    images_np[:, y1:y2, x1:x2, :] = shuffled[:, y1:y2, x1:x2, :]

    # Adjust lambda based on actual box area
    actual_lam = 1.0 - (y2 - y1) * (x2 - x1) / (img_h.numpy() * img_w.numpy())
    mixed_labels = actual_lam * labels + (1 - actual_lam) * tf.gather(labels, indices)

    return tf.constant(images_np), mixed_labels


def mixup_cutmix_generator(images, labels, batch_size=32, mixup_alpha=0.2,
                           cutmix_alpha=0.3, mixup_prob=0.5):
    """Generator that applies Mixup or CutMix with 50/50 probability per batch."""
    n = len(images)
    while True:
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            batch_images = images[batch_idx]
            batch_labels = labels[batch_idx]

            if np.random.random() < mixup_prob:
                batch_images, batch_labels = mixup(
                    batch_images, batch_labels, alpha=mixup_alpha
                )
            else:
                batch_images, batch_labels = cutmix(
                    batch_images, batch_labels, alpha=cutmix_alpha
                )

            yield batch_images, batch_labels


# ═══════════════════════════════════════════════════════════════
# 5. LABEL SMOOTHING LOSS
# ═══════════════════════════════════════════════════════════════

def label_smoothing_loss(num_classes, smoothing=0.1):
    """Cross-entropy with label smoothing for better generalization."""
    def loss_fn(y_true, y_pred):
        y_smooth = y_true * (1.0 - smoothing) + smoothing / num_classes
        return tf.keras.losses.categorical_crossentropy(y_smooth, y_pred)
    return loss_fn


# ═══════════════════════════════════════════════════════════════
# 6. PREPROCESSING FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def apply_clahe(image, clip_limit=2.0, tile_size=(8, 8)):
    """Apply CLAHE on LAB L-channel."""
    import cv2
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def apply_gaussian_blur(image, ksize=(5, 5)):
    """Apply Gaussian blur for noise reduction."""
    import cv2
    return cv2.GaussianBlur(image, ksize, 0)


def load_and_preprocess(image_path, img_size=(224, 224),
                        use_clahe=True, use_gaussian=False,
                        normalize_range='efficientnet'):
    """Load, preprocess, and normalize an image.

    normalize_range options:
        'efficientnet': [-1, 1] via x / 127.5 - 1.0
        'standard':     [0, 1] via x / 255.0
    """
    import cv2
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if use_gaussian:
        img = apply_gaussian_blur(img)
    if use_clahe:
        img = apply_clahe(img)

    img = cv2.resize(img, img_size)

    if normalize_range == 'efficientnet':
        img = img.astype(np.float32) / 127.5 - 1.0
    else:
        img = img.astype(np.float32) / 255.0
    return img


# ═══════════════════════════════════════════════════════════════
# 7. KNOWLEDGE DISTILLATION (Improvement 9)
# ═══════════════════════════════════════════════════════════════

class DistillationLoss(tf.keras.losses.Loss):
    """Knowledge distillation loss: KL divergence on soft targets + hard CE.

    Hinton et al. (2015) - Distilling the Knowledge in a Neural Network.

    Args:
        temperature: Softmax temperature for soft targets (higher = softer)
        alpha: Weight for distillation loss (1-alpha for student CE loss)
    """
    def __init__(self, temperature=3.0, alpha=0.7, **kwargs):
        super().__init__(**kwargs)
        self.temperature = temperature
        self.alpha = alpha

    def call(self, y_true_and_teacher, y_pred):
        # y_true_and_teacher is concatenated: [one_hot_labels, teacher_logits]
        num_classes = tf.shape(y_pred)[-1]
        y_true = y_true_and_teacher[:, :num_classes]
        teacher_logits = y_true_and_teacher[:, num_classes:]

        # Soft targets from teacher
        teacher_soft = tf.nn.softmax(teacher_logits / self.temperature)
        student_soft = tf.nn.softmax(y_pred / self.temperature)

        # KL divergence on soft targets
        distill_loss = tf.keras.losses.kl_divergence(teacher_soft, student_soft)
        distill_loss *= (self.temperature ** 2)

        # Standard CE on hard targets
        student_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)

        return self.alpha * distill_loss + (1 - self.alpha) * student_loss


print("✓ Shared utilities loaded: CBAM, CosineAnnealing, Mixup/CutMix, "
      "LabelSmoothing, Preprocessing, Distillation")
