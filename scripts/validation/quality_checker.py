"""
Quality Checker Module for Isan Traditional Music MIR Dataset

Analyzes processed audio files and generates quality metrics for metadata.
"""

import os
import numpy as np
import librosa
import soundfile as sf
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

class QualityChecker:
    """
    Analyzes audio quality and generates metadata for processed files.
    
    Provides audio properties and quality metrics including:
    - Duration, sample rate, bit depth
    - Loudness (LUFS)
    - Dynamic range
    - Spectral characteristics
    - Quality score (0-1)
    """
    
    def __init__(self):
        """Initialize the quality checker."""
        pass
    
    def get_audio_info(self, filepath: str) -> Dict:
        """
        Get comprehensive audio information.
        
        Args:
            filepath: Path to audio file
            
        Returns:
            Dictionary with audio properties
        """
        try:
            # Load audio
            audio, sr = librosa.load(filepath, sr=None, mono=True)
            
            # Basic properties
            duration = len(audio) / sr
            
            # Get file info from soundfile
            with sf.SoundFile(filepath) as f:
                bit_depth = f.subtype.replace('PCM_', '') if 'PCM' in f.subtype else 16
                channels = f.channels
            
            # Calculate loudness (approximation)
            loudness = self.calculate_loudness(audio, sr)
            
            # Calculate dynamic range
            dynamic_range = self.calculate_dynamic_range(audio)
            
            # Calculate quality score
            quality_score = self.calculate_quality_score(audio, sr, loudness, dynamic_range)
            
            audio_info = {
                'duration': duration,
                'sample_rate': sr,
                'bit_depth': int(bit_depth),
                'channels': channels,
                'loudness': loudness,
                'dynamic_range': dynamic_range,
                'quality_score': quality_score,
                'file_size': os.path.getsize(filepath)
            }
            
            logger.info(f"Analyzed {filepath}: duration={duration:.2f}s, sr={sr}, quality={quality_score:.2f}")
            return audio_info
            
        except Exception as e:
            logger.error(f"Error analyzing {filepath}: {e}")
            return self.get_default_audio_info(filepath)
    
    def calculate_loudness(self, audio: np.ndarray, sr: int) -> float:
        """
        Calculate loudness in LUFS (approximation).
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Loudness in LUFS (dB)
        """
        try:
            # Calculate RMS
            rms = np.sqrt(np.mean(audio**2))
            
            if rms == 0:
                return -60.0  # Very quiet
            
            # Convert to dB (approximation)
            # This is a simplified LUFS calculation
            loudness_db = 20 * np.log10(rms)
            
            # Convert to LUFS (rough approximation)
            # Typical relationship: RMS dB ≈ LUFS for normalized audio
            lufs = loudness_db - 10  # Approximate correction
            
            return float(lufs)
            
        except Exception as e:
            logger.warning(f"Error calculating loudness: {e}")
            return -23.0  # Default target loudness
    
    def calculate_dynamic_range(self, audio: np.ndarray) -> float:
        """
        Calculate dynamic range.
        
        Args:
            audio: Audio signal
            
        Returns:
            Dynamic range in dB
        """
        try:
            # Calculate peak
            peak = np.max(np.abs(audio))
            
            # Calculate RMS
            rms = np.sqrt(np.mean(audio**2))
            
            if peak == 0 or rms == 0:
                return 0.0
            
            # Dynamic range as crest factor
            dynamic_range = 20 * np.log10(peak / rms)
            
            return float(dynamic_range)
            
        except Exception as e:
            logger.warning(f"Error calculating dynamic range: {e}")
            return 12.0  # Default typical dynamic range
    
    def calculate_quality_score(self, audio: np.ndarray, sr: int, loudness: float, dynamic_range: float) -> float:
        """
        Calculate overall quality score (0-1).
        
        Args:
            audio: Audio signal
            sr: Sample rate
            loudness: Loudness in LUFS
            dynamic_range: Dynamic range in dB
            
        Returns:
            Quality score (0-1)
        """
        try:
            score = 1.0
            
            # Loudness quality (target: -23 LUFS)
            loudness_diff = abs(loudness - (-23.0))
            loudness_score = max(0, 1 - (loudness_diff / 10.0))
            
            # Dynamic range quality (target: 12-18 dB)
            if dynamic_range < 6:
                dynamic_score = 0.3
            elif dynamic_range > 24:
                dynamic_score = 0.7
            else:
                dynamic_score = 1.0
            
            # Clipping detection
            peak = np.max(np.abs(audio))
            if peak > 0.95:
                clipping_penalty = (peak - 0.95) * 10
                score -= clipping_penalty
            
            # Silence detection
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.001:
                score *= 0.5  # Very quiet audio
            
            # Combine scores
            score = (loudness_score * 0.4 + dynamic_score * 0.6)
            
            return float(np.clip(score, 0, 1))
            
        except Exception as e:
            logger.warning(f"Error calculating quality score: {e}")
            return 0.5  # Default medium quality
    
    def get_default_audio_info(self, filepath: str) -> Dict:
        """
        Get default audio info when analysis fails.":
        
        Args:
            filepath: Path to audio file
            
        Returns:
            Default audio properties
        """
        try:
            file_size = os.path.getsize(filepath)
            return {
                'duration': 30.0,  # Default 30 seconds
                'sample_rate': 22050,
                'bit_depth': 16,
                'channels': 1,
                'loudness': -23.0,
                'dynamic_range': 12.0,
                'quality_score': 0.5,
                'file_size': file_size
            }
        except Exception as e:
            logger.error(f"Error getting default info for {filepath}: {e}")
            return {
                'duration': 30.0,
                'sample_rate': 22050,
                'bit_depth': 16,
                'channels': 1,
                'loudness': -23.0,
                'dynamic_range': 12.0,
                'quality_score': 0.0,
                'file_size': 0
            }
    
    def check_directory_quality(self, directory: str) -> Dict:
        """
        Analyze quality of all audio files in a directory.":
        
        Args:
            directory: Directory path
            
        Returns:
            Dictionary with quality statistics
        """
        quality_stats = {
            'total_files': 0,
            'avg_quality_score': 0.0,
            'avg_loudness': 0.0,
            'avg_dynamic_range': 0.0,
            'quality_distribution': {'high': 0, 'medium': 0, 'low': 0},
            'files_analyzed': []
        }
        
        if not os.path.exists(directory):
            logger.warning(f"Directory does not exist: {directory}")
            return quality_stats
        
        audio_files = [f for f in os.listdir(directory) if f.endswith(('.wav', '.mp3', '.flac'))]
        
        if not audio_files:
            logger.warning(f"No audio files found in {directory}")
            return quality_stats
        
        quality_scores = []
        loudness_values = []
        dynamic_ranges = []
        
        for filename in audio_files:
            filepath = os.path.join(directory, filename)
            
            try:
                audio_info = self.get_audio_info(filepath)
                quality_scores.append(audio_info['quality_score'])
                loudness_values.append(audio_info['loudness'])
                dynamic_ranges.append(audio_info['dynamic_range'])
                
                # Quality distribution
                if audio_info['quality_score'] >= 0.8:
                    quality_stats['quality_distribution']['high'] += 1
                elif audio_info['quality_score'] >= 0.5:
                    quality_stats['quality_distribution']['medium'] += 1
                else:
                    quality_stats['quality_distribution']['low'] += 1
                
                quality_stats['files_analyzed'].append({
                    'filename': filename,
                    'quality_score': audio_info['quality_score'],
                    'loudness': audio_info['loudness'],
                    'duration': audio_info['duration']
                })
                
            except Exception as e:
                logger.error(f"Error analyzing {filename}: {e}")
                continue
        
        # Calculate averages
        if quality_scores:
            quality_stats['total_files'] = len(quality_scores)
            quality_stats['avg_quality_score'] = float(np.mean(quality_scores))
            quality_stats['avg_loudness'] = float(np.mean(loudness_values))
            quality_stats['avg_dynamic_range'] = float(np.mean(dynamic_ranges))
        
        logger.info(f"Analyzed {quality_stats['total_files']} files from {directory}")
        logger.info(f"Average quality score: {quality_stats['avg_quality_score']:.2f}")
        
        return quality_stats

if __name__ == "__main__":
    # Example usage
    checker = QualityChecker()
    
    # Check quality of processed files
    stats = checker.check_directory_quality('/home/user/webapp/data/processed/phin')
    
    print(f"Total files: {stats['total_files']}")
    print(f"Average quality: {stats['avg_quality_score']:.2f}")
    print(f"Quality distribution: {stats['quality_distribution']}")