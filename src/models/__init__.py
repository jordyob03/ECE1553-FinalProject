from .eeg_cnn import EEGCNN
from .eeg_imu_cnn import EEGIMUCNN
from .motion_adaptive_cnn import MotionAdaptiveCNN

MODELS = {"eeg_cnn": EEGCNN, "eeg_imu_cnn": EEGIMUCNN, "motion_adaptive": MotionAdaptiveCNN}
