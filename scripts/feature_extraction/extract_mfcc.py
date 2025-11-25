"""
MFCC Feature Extraction Module for Isan Traditional Music MIR Dataset

Extracts Mel-Frequency Cepstral Coefficients (MFCCs) and other audio features
for machine learning analysis of traditional Isan music.

Features extracted:
- MFCCs (Mel-Frequency Cepstral Coefficients)
- Spectral features (centroid, bandwidth, rolloff, zero-crossing rate)
- Chroma features
- Tempo and beat information
- Spectral contrast
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from typing import Optional, Dict, Tuple, List
import logging
import json

logger = logging.getLogger(__name__)

class MFCCExtractor:
    """
    Extracts MFCC and related audio features for MIR analysis.
    
    Optimized for traditional Isan music characteristics:
    - Phin: Focus on plucked string characteristics
    - Khaen: Focus on polyphonic wind instrument features
    - Ensemble: Combined instrument analysis
    """
    
    def __init__(self,
                 n_mfcc: int = 40,
                 hop_length: int = 512,
                 n_fft: int = 2048,
                 win_length: Optional[int] = None,
                 window: str = 'hann',
                 fmin: float = 20.0,
                 fmax: Optional[float] = None,
                 n_mels: int = 128):
        """
        Initialize the MFCC extractor.
        
        Args:
            n_mfcc: Number of MFCC coefficients
            hop_length: Hop length for STFT
            n_fft: FFT window size
            win_length: Window length (default: n_fft)
            window: Window type
            fmin: Minimum frequency for mel scale
            fmax: Maximum frequency for mel scale (default: sr/2)
            n_mels: Number of mel bands
        """
        self.n_mfcc = n_mfcc
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.win_length = win_length or n_fft
        self.window = window
        self.fmin = fmin
        self.fmax = fmax
        self.n_mels = n_mels
    
    def extract_mfcc(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract MFCC features from audio.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            MFCC features (n_mfcc, n_frames)
        """
        # Set fmax if not provided
        if self.fmax is None:
            self.fmax = sr / 2
        
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=self.n_mfcc,
            hop_length=self.hop_length,
            n_fft=self.n_fft,
            win_length=self.win_length,
            window=self.window,
            fmin=self.fmin,
            fmax=self.fmax,
            n_mels=self.n_mels
        )
        
        logger.info(f"Extracted MFCC: {mfcc.shape}")
        return mfcc
    
    def extract_spectral_features(self, audio: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        """
        Extract spectral features.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=audio, sr=sr, hop_length=self.hop_length
        )
        
        # Spectral bandwidth
        features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
            y=audio, sr=sr, hop_length=self.hop_length
        )
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=audio, sr=sr, hop_length=self.hop_length
        )
        
        # Zero crossing rate
        features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
            audio, hop_length=self.hop_length
        )
        
        logger.info(f"Extracted spectral features: {len(features)} features")
        return features
    
    def extract_chroma_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract chroma features (useful for harmonic analysis).
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Chroma features (12, n_frames)
        """
        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sr, hop_length=self.hop_length, n_fft=self.n_fft
        )
        
        logger.info(f"Extracted chroma features: {chroma.shape}")
        return chroma
    
    def extract_tempo_features(self, audio: np.ndarray, sr: int) -> Dict[str, float]:
        """
        Extract tempo and beat information.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Dictionary with tempo information
        """
        # Estimate tempo
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr, hop_length=self.hop_length)
        
        features = {
            'tempo': float(tempo),
            'hop_length': self.hop_length,
            'sr': sr
        }
        
        logger.info(f"Extracted tempo: {tempo:.1f} BPM")
        return features
    
    def extract_all_features(self, audio_path: str) -> Dict:
        """
        Extract all features from an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing all extracted features
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=None, mono=True)
            logger.info(f"Loaded audio: {audio_path}, sr={sr}, duration={len(audio)/sr:.2f}s")
            
            # Extract features
            features = {}
            
            # MFCC
            features['mfcc'] = self.extract_mfcc(audio, sr)
            
            # Spectral features
            spectral_features = self.extract_spectral_features(audio, sr)
            features.update(spectral_features)
            
            # Chroma
            features['chroma'] = self.extract_chroma_features(audio, sr)
            
            # Tempo
            tempo_features = self.extract_tempo_features(audio, sr)
            features.update(tempo_features)
            
            # Add metadata
            features['audio_path'] = audio_path
            features['sample_rate'] = sr
            features['duration'] = len(audio) / sr
            features['n_frames'] = features['mfcc'].shape[1]
            
            logger.info(f"Extracted all features from {audio_path}")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {audio_path}: {e}")
            raise
    
    def save_features(self, features: Dict, output_path: str) -> None:
        """
        Save features to NPZ file.
        
        Args:
            features: Dictionary of features
            output_path: Path to save features
        """
        # Convert numpy arrays to lists for JSON serialization
        features_json = {}
        for key, value in features.items():
            if isinstance(value, np.ndarray):
                # Save array to NPZ
                np.savez_compressed(output_path.replace('.npz', f'_{key}.npz'), data=value)
                features_json[key + '_path'] = output_path.replace('.npz', f'_{key}.npz')
            else:
                features_json[key] = value
        
        # Save metadata as JSON
        json_path = output_path.replace('.npz', '_metadata.json')
        with open(json_path, 'w') as f:
            json.dump(features_json, f, indent=2)
        
        logger.info(f"Saved features to {output_path}")
    
    def extract_file(self, audio_path: str, output_path: str) -> bool:
        """
        Extract features from a single audio file and save them.":
        
        Args:
            audio_path: Path to audio file
            output_path: Path to save features
            
        Returns:
            True if successful, False otherwise
        """
        try:
            features = self.extract_all_features(audio_path)
            self.save_features(features, output_path)
            return True
        except Exception as e:
            logger.error(f"Error processing {audio_path}: {e}")
            return False
    
    def extract_directory(self, input_dir: str, output_dir: str) -> List[str]:
        """
        Extract features from all audio files in a directory.":
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            
        Returns:
            List of successfully processed files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        supported_formats = ('.wav', '.mp3', '.flac', '.m4a', '.aac')
        processed_files = []
        
        for filename in os.listdir(input_dir):
            if filename.lower().endswith(supported_formats):
                input_path = os.path.join(input_dir, filename)
                output_filename = os.path.splitext(filename)[0] + '_features.npz'
                output_path = os.path.join(output_dir, output_filename)
                
                if self.extract_file(input_path, output_path):
                    processed_files.append(output_filename)
        
        logger.info(f"Extracted features from {len(processed_files)} files in {input_dir}")
        return processed_files
    
    def visualize_features(self, features: Dict, save_path: str) -> None:
        """
        Visualize extracted features.":
        
        Args:
            features: Dictionary of features
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # MFCC
        if 'mfcc' in features:
            im = axes[0].imshow(features['mfcc'], aspect='auto', origin='lower')
            axes[0].set_title('MFCC')
            axes[0].set_ylabel('MFCC Coefficients')
            plt.colorbar(im, ax=axes[0])
        
        # Spectral centroid
        if 'spectral_centroid' in features:
            axes[1].plot(features['spectral_centroid'][0])
            axes[1].set_title('Spectral Centroid')
            axes[1].set_ylabel('Frequency (Hz)')
        
        # Chroma
        if 'chroma' in features:
            im = axes[2].imshow(features['chroma'], aspect='auto', origin='lower')
            axes[2].set_title('Chroma Features')
            axes[2].set_ylabel('Pitch Class')
            axes[2].set_xlabel('Time Frames')
            plt.colorbar(im, ax=axes[2])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved feature visualization to {save_path}")

if __name__ == "__main__":
    # Example usage
    extractor = MFCCExtractor(
        n_mfcc=40,
        hop_length=512,
        n_fft=2048
    )
    
    # Extract features from a file
    features = extractor.extract_all_features('/home/user/webapp/data/processed/phin/sample.wav')
    
    # Visualize
    extractor.visualize_features(features, '/home/user/webapp/data/features/phin_sample_features.png')
    
    print(f"Extracted {len(features)} features")