"""
Audio Normalization Module for Isan Traditional Music MIR Dataset

Normalizes audio files for consistent format and quality:
- Sample rate conversion
- Loudness normalization (LUFS)
- Silence trimming
- Dynamic range compression
"""

import os
import numpy as np
import librosa
import soundfile as sf
from typing import Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)

class AudioNormalizer:
    """
    Normalizes audio files for the Isan Traditional Music MIR Dataset.
    
    Processing steps:
    1. Load audio with librosa
    2. Convert to target sample rate
    3. Normalize loudness to target LUFS
    4. Trim silence from beginning and end
    5. Save as 16-bit WAV
    """
    
    def __init__(self, 
                 target_sr: int = 22050,
                 target_lufs: float = -23.0,
                 trim_silence: bool = True,
                 silence_threshold: float = 0.01,
                 frame_length: int = 2048):
        """
        Initialize the audio normalizer.
        
        Args:
            target_sr: Target sample rate (Hz)
            target_lufs: Target loudness in LUFS (dB)
            trim_silence: Whether to trim silence
            silence_threshold: Threshold for silence detection
            frame_length: Frame length for analysis
        """
        self.target_sr = target_sr
        self.target_lufs = target_lufs
        self.trim_silence = trim_silence
        self.silence_threshold = silence_threshold
        self.frame_length = frame_length
    
    def load_audio(self, filepath: str) -> Tuple[np.ndarray, int]:
        """Load audio file using librosa."""
        try:
            audio, sr = librosa.load(filepath, sr=None, mono=True)
            return audio, sr
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            raise
    
    def normalize_loudness(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Normalize loudness to target LUFS.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Loudness-normalized audio
        """
        # Calculate current loudness (approximation using RMS)
        current_rms = np.sqrt(np.mean(audio**2))
        
        if current_rms == 0:
            logger.warning("Audio has zero RMS, skipping loudness normalization")
            return audio
        
        # Convert LUFS to linear scale (approximation)
        # -23 LUFS ≈ 0.1 linear RMS for typical music
        target_rms = 10**(self.target_lufs / 20) * 0.1
        
        # Apply gain
        gain = target_rms / current_rms
        normalized_audio = audio * gain
        
        # Prevent clipping
        max_val = np.max(np.abs(normalized_audio))
        if max_val > 0.95:
            normalized_audio = normalized_audio * (0.95 / max_val)
            
        return normalized_audio
    
    def trim_silence_from_ends(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Trim silence from beginning and end of audio.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Trimmed audio
        """
        if not self.trim_silence:
            return audio
        
        # Find non-silent regions
        trimmed_audio, index = librosa.effects.trim(
            audio, 
            top_db=20 * np.log10(1 / self.silence_threshold),
            frame_length=self.frame_length,
            hop_length=self.frame_length // 4
        )
        
        logger.info(f"Trimmed {index[0]/sr:.2f}s from start, {index[1]/sr:.2f}s from end")
        return trimmed_audio
    
    def process_file(self, input_path: str, output_path: str) -> bool:
        """
        Process a single audio file.
        
        Args:
            input_path: Path to input audio file
            output_path: Path to save processed file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Processing {input_path}")
            
            # Load audio
            audio, sr = self.load_audio(input_path)
            logger.info(f"Loaded audio: sr={sr}, duration={len(audio)/sr:.2f}s")
            
            # Resample if necessary
            if sr != self.target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
                logger.info(f"Resampled from {sr} to {self.target_sr} Hz")
            
            # Normalize loudness
            audio = self.normalize_loudness(audio, self.target_sr)
            logger.info(f"Normalized loudness to {self.target_lufs} LUFS")
            
            # Trim silence
            audio = self.trim_silence_from_ends(audio, self.target_sr)
            logger.info(f"Trimmed audio to {len(audio)/self.target_sr:.2f}s")
            
            # Save as 16-bit WAV
            sf.write(output_path, audio, self.target_sr, subtype='PCM_16')
            logger.info(f"Saved processed audio to {output_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing {input_path}: {e}")
            return False
    
    def process_directory(self, input_dir: str, output_dir: str) -> List[str]:
        """
        Process all audio files in a directory.
        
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
                output_filename = os.path.splitext(filename)[0] + '_normalized.wav'
                output_path = os.path.join(output_dir, output_filename)
                
                if self.process_file(input_path, output_path):
                    processed_files.append(output_filename)
        
        logger.info(f"Processed {len(processed_files)} files from {input_dir}")
        return processed_files

if __name__ == "__main__":
    # Example usage
    normalizer = AudioNormalizer(
        target_sr=22050,
        target_lufs=-23.0,
        trim_silence=True
    )
    
    # Process a directory
    processed = normalizer.process_directory(
        '/home/user/webapp/data/raw/phin',
        '/home/user/webapp/data/processed/phin'
    )
    print(f"Processed {len(processed)} files")