"""
Sample Audio Generator for Isan Traditional Music MIR Dataset

Generates synthetic audio samples that simulate characteristics of:
- Phin (พิณ): Plucked string instrument with metallic tone
- Khaen (แคน): Polyphonic bamboo mouth organ
- Ensemble: Combined instruments

This allows testing the audio processing pipeline without real audio files.
"""

import os
import numpy as np
import soundfile as sf
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class SampleAudioGenerator:
    """
    Generates synthetic audio samples that simulate Isan traditional instruments.
    """
    
    def __init__(self, sample_rate: int = 22050, duration_range: Tuple[float, float] = (3.0, 15.0)):
        """
        Initialize the sample generator.
        
        Args:
            sample_rate: Target sample rate
            duration_range: Min and max duration in seconds
        """
        self.sample_rate = sample_rate
        self.duration_range = duration_range
    
    def generate_phin_tone(self, duration: float, fundamental_freq: float = 220.0) -> np.ndarray:
        """
        Generate a Phin-like tone with metallic characteristics.
        
        Args:
            duration: Duration in seconds
            fundamental_freq: Fundamental frequency (Hz)
            
        Returns:
            Audio signal
        """
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        # Phin has a metallic, plucked sound
        # Fundamental + harmonics with metallic character
        signal = np.zeros_like(t)
        
        # Add fundamental and harmonics
        for i, harmonic in enumerate([1, 2, 3, 4, 5]):
            freq = fundamental_freq * harmonic
            amplitude = 1.0 / (harmonic + 1)  # Harmonics decay
            
            # Add some metallic character with slight frequency modulation
            modulation = 1.0 + 0.02 * np.sin(2 * np.pi * 5 * t)
            
            signal += amplitude * np.sin(2 * np.pi * freq * t * modulation)
        
        # Add plucked string decay
        decay = np.exp(-t * 2.0)  # Exponential decay
        signal *= decay
        
        # Add some noise for string character
        noise = 0.05 * np.random.normal(0, 1, len(t))
        signal += noise
        
        # Apply gentle low-pass filter effect
        signal = self._simple_lowpass(signal, cutoff=0.3)
        
        return signal
    
    def generate_khaen_drone(self, duration: float, base_freq: float = 220.0) -> np.ndarray:
        """
        Generate a Khaen-like polyphonic drone.
        
        Args:
            duration: Duration in seconds
            base_freq: Base frequency (Hz)
            
        Returns:
            Audio signal
        """
        t = np.linspace(0, duration, int(duration * self.sample_rate))
        
        # Khaen produces multiple pipes simultaneously
        signal = np.zeros_like(t)
        
        # Generate multiple pipe tones (typical Khaen intervals)
        pipe_intervals = [0, 200, 350, 500, 700, 850, 1000]  # cents
        
        for i, interval in enumerate(pipe_intervals):
            # Convert cents to frequency ratio
            freq_ratio = 2 ** (interval / 1200)
            freq = base_freq * freq_ratio
            
            # Each pipe has slightly different amplitude and character
            amplitude = 0.8 / (i + 1)
            
            # Add breathy character with noise
            pipe_tone = amplitude * np.sin(2 * np.pi * freq * t)
            breath_noise = 0.1 * amplitude * np.random.normal(0, 1, len(t))
            
            # Combine tone and noise
            pipe_signal = pipe_tone + breath_noise
            
            # Add slight amplitude modulation for natural character
            modulation = 1.0 + 0.1 * np.sin(2 * np.pi * 0.5 * t)
            pipe_signal *= modulation
            
            signal += pipe_signal
        
        # Add subtle phasing effect
        phase_shift = 0.01 * np.sin(2 * np.pi * 0.2 * t)
        signal *= (1.0 + phase_shift)
        
        # Gentle low-pass for bamboo character
        signal = self._simple_lowpass(signal, cutoff=0.4)
        
        return signal
    
    def generate_ensemble_pattern(self, duration: float) -> np.ndarray:
        """
        Generate an ensemble pattern combining Phin and Khaen characteristics.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Audio signal
        """
        # Generate parts with same length
        target_length = int(duration * self.sample_rate)
        
        # Generate Phin part
        phin_part = self.generate_phin_tone(duration, fundamental_freq=220.0)
        
        # Generate Khaen part
        khaen_part = self.generate_khaen_drone(duration, base_freq=330.0)
        
        # Ensure both parts have same length
        phin_part = self._ensure_length(phin_part, target_length)
        khaen_part = self._ensure_length(khaen_part, target_length)
        
        # Create rhythmic pattern
        t = np.linspace(0, duration, target_length)
        pattern = np.sin(2 * np.pi * 0.5 * t)  # 0.5 Hz rhythm
        envelope = 0.5 + 0.5 * pattern
        
        # Apply envelope to both parts
        phin_part *= envelope
        khaen_part *= (1.0 - envelope * 0.5)
        
        # Combine
        ensemble = 0.7 * phin_part + 0.5 * khaen_part
        
        # Add some reverb-like effect
        ensemble = self._simple_reverb(ensemble)
        
        return ensemble
    
    def _simple_lowpass(self, signal: np.ndarray, cutoff: float) -> np.ndarray:
        """Apply simple low-pass filter."""
        # Simple moving average filter
        window_size = max(3, int(cutoff * len(signal)))
        if window_size % 2 == 0:
            window_size += 1
        
        # Pad signal to handle edges
        pad = window_size // 2
        padded = np.pad(signal, pad, mode='edge')
        
        # Apply moving average
        filtered = np.convolve(padded, np.ones(window_size)/window_size, mode='same')
        
        # Remove padding
        return filtered[pad:-pad]
    
    def _ensure_length(self, signal: np.ndarray, target_length: int) -> np.ndarray:
        """Ensure signal has target length by padding or truncating."""
        current_length = len(signal)
        
        if current_length == target_length:
            return signal
        elif current_length < target_length:
            # Pad with zeros
            pad_length = target_length - current_length
            return np.pad(signal, (0, pad_length), mode='constant', constant_values=0)
        else:
            # Truncate
            return signal[:target_length]
    
    def _simple_reverb(self, signal: np.ndarray, delay_ms: float = 50.0, decay: float = 0.3) -> np.ndarray:
        """Apply simple reverb effect."""
        delay_samples = int(delay_ms * self.sample_rate / 1000)
        
        # Create delayed signal
        delayed = np.zeros_like(signal)
        if delay_samples < len(signal):
            delayed[delay_samples:] = signal[:-delay_samples] * decay
        
        # Combine
        return signal + delayed
    
    def generate_sample(self, instrument_type: str, duration: Optional[float] = None) -> np.ndarray:
        """
        Generate a sample for a specific instrument type.":
        
        Args:
            instrument_type: 'phin', 'khaen', or 'ensemble'
            duration: Duration in seconds (random if None)
            
        Returns:
            Audio signal
        """
        if duration is None:
            duration = np.random.uniform(*self.duration_range)
        
        if instrument_type == 'phin':
            # Vary fundamental frequency for different Phin sizes
            fundamental = np.random.uniform(150, 300)
            return self.generate_phin_tone(duration, fundamental)
        
        elif instrument_type == 'khaen':
            # Vary base frequency for different Khaen types
            base_freq = np.random.uniform(180, 250)
            return self.generate_khaen_drone(duration, base_freq)
        
        elif instrument_type == 'ensemble':
            return self.generate_ensemble_pattern(duration)
        
        else:
            raise ValueError(f"Unknown instrument type: {instrument_type}")
    
    def save_sample(self, audio: np.ndarray, output_path: str) -> None:
        """
        Save audio sample to file.":
        
        Args:
            audio: Audio signal
            output_path: Output file path
        """
        # Normalize to prevent clipping
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95
        
        # Save as 16-bit WAV
        sf.write(output_path, audio, self.sample_rate, subtype='PCM_16')
        logger.info(f"Saved sample to {output_path}")
    
    def generate_dataset(self, output_dir: str, samples_per_instrument: int = 10) -> None:
        """
        Generate a complete dataset of samples.":
        
        Args:
            output_dir: Output directory
            samples_per_instrument: Number of samples per instrument type
        """
        os.makedirs(output_dir, exist_ok=True)
        
        instruments = ['phin', 'khaen', 'ensemble']
        
        for instrument in instruments:
            instrument_dir = os.path.join(output_dir, instrument)
            os.makedirs(instrument_dir, exist_ok=True)
            
            for i in range(samples_per_instrument):
                # Generate sample
                audio = self.generate_sample(instrument)
                
                # Create filename
                duration = len(audio) / self.sample_rate
                filename = f"{instrument}_sample_{i+1:03d}_{duration:.1f}s.wav"
                filepath = os.path.join(instrument_dir, filename)
                
                # Save
                self.save_sample(audio, filepath)
        
        logger.info(f"Generated dataset with {samples_per_instrument} samples per instrument")

if __name__ == "__main__":
    # Generate sample dataset
    generator = SampleAudioGenerator(sample_rate=22050)
    
    # Generate samples for testing
    generator.generate_dataset('/home/user/webapp/data/raw', samples_per_instrument=5)
    
    print("Sample audio dataset generated successfully!")
    print("Check /home/user/webapp/data/raw for the generated samples.")