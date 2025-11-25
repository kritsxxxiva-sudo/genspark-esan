"""
Unit tests for audio validation module.
Tests the AudioValidator class functionality.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
import tempfile
import os

# Import the actual AudioValidator
from scripts.validation.audio_validator import AudioValidator


class TestAudioValidator(unittest.TestCase):
    """Test cases for AudioValidator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.validator = AudioValidator()
        self.test_audio_data = np.random.randn(22050) * 0.1  # 1 second of audio at -20dB
        self.test_sample_rate = 22050
        
    def test_init_default_values(self):
        """Test AudioValidator initialization with default values."""
        self.assertEqual(self.validator.sample_rate, 22050)
        self.assertEqual(self.validator.bit_depth, 16)
        self.assertEqual(self.validator.channels, 1)
        self.assertEqual(self.validator.min_duration, 3.0)
        self.assertEqual(self.validator.max_duration, 60.0)
        self.assertEqual(self.validator.min_snr, 30.0)
        self.assertEqual(self.validator.max_silence_ratio, 0.3)
        self.assertEqual(self.validator.max_clipping_ratio, 0.01)
        
    def test_init_custom_values(self):
        """Test AudioValidator initialization with custom values."""
        custom_validator = AudioValidator(
            sample_rate=44100,
            bit_depth=24,
            channels=2,
            min_duration=5.0,
            max_duration=120.0,
            min_snr=40.0,
            max_silence_ratio=0.2,
            max_clipping_ratio=0.005
        )
        self.assertEqual(custom_validator.sample_rate, 44100)
        self.assertEqual(custom_validator.bit_depth, 24)
        self.assertEqual(custom_validator.channels, 2)
        self.assertEqual(custom_validator.min_duration, 5.0)
        self.assertEqual(custom_validator.max_duration, 120.0)
        self.assertEqual(custom_validator.min_snr, 40.0)
        self.assertEqual(custom_validator.max_silence_ratio, 0.2)
        self.assertEqual(custom_validator.max_clipping_ratio, 0.005)
        
    @patch('librosa.load')
    @patch('soundfile.info')
    @patch('os.path.exists')
    def test_validate_file_valid_audio(self, mock_exists, mock_sf_info, mock_librosa_load):
        """Test validate_file with valid audio."""
        # Setup mocks
        mock_exists.return_value = True
        mock_librosa_load.return_value = (self.test_audio_data, self.test_sample_rate)
        
        # Mock soundfile info
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = len(self.test_audio_data)
        mock_sf_info.return_value = mock_info
        
        # Test
        result = self.validator.validate_file('test_audio.wav')
        
        # Assertions
        self.assertIsInstance(result, dict)
        self.assertIn('file_path', result)
        self.assertIn('valid', result)
        self.assertIn('errors', result)
        self.assertIn('warnings', result)
        self.assertIn('metrics', result)
        
    @patch('librosa.load')
    @patch('soundfile.info')
    @patch('os.path.exists')
    def test_validate_file_not_found(self, mock_exists, mock_sf_info, mock_librosa_load):
        """Test validate_file with non-existent file."""
        mock_exists.return_value = False
        
        result = self.validator.validate_file('/nonexistent/file.wav')
        
        self.assertFalse(result['valid'])
        self.assertIn("File does not exist", result['errors'])
        
    @patch('librosa.load')
    @patch('soundfile.info')
    @patch('os.path.exists')
    def test_validate_file_format_validation(self, mock_exists, mock_sf_info, mock_librosa_load):
        """Test format validation in validate_file."""
        mock_exists.return_value = True
        mock_librosa_load.return_value = (self.test_audio_data, self.test_sample_rate)
        
        # Mock soundfile info with wrong format
        mock_info = Mock()
        mock_info.channels = 2  # Wrong channels
        mock_info.frames = len(self.test_audio_data)
        mock_sf_info.return_value = mock_info
        
        # Create a temporary file to avoid the "No such file or directory" error
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(b'dummy audio data')
            tmp_path = tmp.name
        
        try:
            result = self.validator.validate_file(tmp_path)
            
            self.assertFalse(result['valid'])
            self.assertTrue(any('Channel count mismatch' in error for error in result['errors']))
        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        
    def test_validate_format_method(self):
        """Test _validate_format method directly."""
        # Mock info with correct format - 3 seconds to meet minimum duration
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = 22050 * 3  # 3 seconds
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        # Should be valid - no errors expected
        self.assertTrue(is_valid)
        self.assertEqual(len(results['errors']), 0)
        
    def test_validate_format_wrong_channels(self):
        """Test _validate_format with wrong number of channels."""
        mock_info = Mock()
        mock_info.channels = 2  # Wrong channels
        mock_info.frames = 22050
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        self.assertFalse(is_valid)
        self.assertTrue(any('Channel count mismatch' in error for error in results['errors']))
        
    def test_validate_format_duration_too_short(self):
        """Test _validate_format with duration too short."""
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = 11025  # 0.5 seconds - too short (min is 3.0s)
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        self.assertFalse(is_valid)
        self.assertTrue(any('Duration too short' in error for error in results['errors']))
        
    def test_validate_format_duration_too_long(self):
        """Test _validate_format with duration too long."""
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = 22050 * 70  # 70 seconds - too long (max is 60s)
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        self.assertFalse(is_valid)
        self.assertTrue(any('Duration too long' in error for error in results['errors']))
        
    def test_validate_content_method(self):
        """Test _validate_content method directly."""
        # Create audio data with significant clipping (above threshold)
        audio_with_clipping = self.test_audio_data.copy()
        # Set many samples to clipping level (above 0.99)
        audio_with_clipping[100:500] = 0.995  # This should exceed max_clipping_ratio
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_content(audio_with_clipping, self.test_sample_rate, results)
        
        self.assertFalse(is_valid)  # Should fail due to clipping
        self.assertTrue(any('Excessive clipping' in error for error in results['errors']))
        
    def test_validate_content_with_silence(self):
        """Test _validate_content with high silence ratio."""
        # Create audio data with high silence (most samples near zero)
        audio_with_silence = np.zeros(22050)  # All silent
        audio_with_silence[1000:2000] = 0.001  # Very quiet section
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_content(audio_with_silence, self.test_sample_rate, results)
        
        # Should pass but with warnings about silence
        self.assertTrue(is_valid)
        # Should have warnings about high silence ratio
        self.assertTrue(any('High silence ratio' in warning for warning in results['warnings']) or 
                       any('silence' in warning.lower() for warning in results['warnings']))
        
    def test_calculate_quality_metrics(self):
        """Test _calculate_quality_metrics method."""
        metrics = self.validator._calculate_quality_metrics(self.test_audio_data, self.test_sample_rate)
        
        self.assertIn('snr_db', metrics)
        self.assertIn('dynamic_range', metrics)
        self.assertIn('rms_level', metrics)
        self.assertIn('zero_crossing_rate', metrics)
        
        # SNR should be reasonable
        self.assertGreater(metrics['snr_db'], 0)
        
    def test_validate_quality_method(self):
        """Test _validate_quality method."""
        # Good quality metrics
        good_metrics = {
            'snr_db': 35.0,
            'dynamic_range': 0.5
        }
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_quality(good_metrics, results)
        
        self.assertTrue(is_valid)
        self.assertEqual(len(results['errors']), 0)
        
    def test_validate_quality_low_snr(self):
        """Test _validate_quality with low SNR."""
        # Poor quality metrics
        poor_metrics = {
            'snr_db': 20.0,  # Below minimum
            'dynamic_range': 0.1
        }
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_quality(poor_metrics, results)
        
        self.assertFalse(is_valid)
        self.assertTrue(any('SNR too low' in error for error in results['errors']))
        
    def test_calculate_overall_score(self):
        """Test _calculate_overall_score method."""
        # Perfect results
        perfect_results = {
            'errors': [],
            'warnings': [],
            'metrics': {'snr_db': 45}
        }
        
        score = self.validator._calculate_overall_score(perfect_results)
        self.assertGreater(score, 0.9)  # Should be close to 1.0
        
        # Poor results
        poor_results = {
            'errors': ['Error 1', 'Error 2'],
            'warnings': ['Warning 1'],
            'metrics': {'snr_db': 25}
        }
        
        score = self.validator._calculate_overall_score(poor_results)
        self.assertLess(score, 0.8)  # Should be lower
        
    @patch('os.walk')
    @patch('os.path.exists')
    def test_validate_directory(self, mock_exists, mock_walk):
        """Test validate_directory method."""
        mock_exists.return_value = True
        mock_walk.return_value = [
            ('/test/dir', [], ['audio1.wav', 'audio2.wav', 'readme.txt'])
        ]
        
        # Mock validate_file to avoid actual audio processing
        with patch.object(self.validator, 'validate_file') as mock_validate:
            mock_validate.return_value = {'valid': True, 'file_path': 'test.wav'}
            
            results = self.validator.validate_directory('/test/dir')
            
            # Should validate 2 audio files
            self.assertEqual(len(results), 2)
            self.assertEqual(mock_validate.call_count, 2)
            
    def test_validate_directory_nonexistent(self):
        """Test validate_directory with non-existent directory."""
        with patch('os.path.exists', return_value=False):
            results = self.validator.validate_directory('/nonexistent')
            self.assertEqual(len(results), 0)
            
    def test_generate_validation_report(self):
        """Test generate_validation_report method."""
        # Create mock results
        results = [
            {
                'file_path': 'audio1.wav',
                'valid': True,
                'errors': [],
                'warnings': [],
                'quality_score': 0.9,
                'metrics': {'duration': 5.0}
            },
            {
                'file_path': 'audio2.wav', 
                'valid': False,
                'errors': ['Sample rate mismatch'],
                'warnings': ['Low dynamic range'],
                'quality_score': 0.5,
                'metrics': {'duration': 3.0}
            }
        ]
        
        report = self.validator.generate_validation_report(results)
        
        self.assertIn('summary', report)
        self.assertIn('most_common_errors', report)
        self.assertIn('most_common_warnings', report)
        self.assertIn('validation_results', report)
        
        summary = report['summary']
        self.assertEqual(summary['total_files'], 2)
        self.assertEqual(summary['valid_files'], 1)
        self.assertEqual(summary['invalid_files'], 1)
        self.assertEqual(summary['validity_rate'], 50.0)
        
    def test_generate_validation_report_empty(self):
        """Test generate_validation_report with empty results."""
        report = self.validator.generate_validation_report([])
        self.assertIn('message', report)
        self.assertEqual(report['message'], 'No files validated')


class TestAudioValidatorEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.validator = AudioValidator()
        
    def test_empty_audio_data(self):
        """Test with empty audio data."""
        empty_audio = np.array([])
        results = {'errors': [], 'warnings': []}
        
        # Should handle gracefully
        is_valid = self.validator._validate_content(empty_audio, 22050, results)
        self.assertTrue(is_valid)  # Empty audio should not crash
        
    def test_extreme_audio_values(self):
        """Test with extreme audio values."""
        extreme_audio = np.ones(22050) * 10.0  # Very loud
        results = {'errors': [], 'warnings': []}
        
        is_valid = self.validator._validate_content(extreme_audio, 22050, results)
        # Should detect clipping
        self.assertFalse(is_valid)
        
    def test_negative_durations(self):
        """Test with negative duration values."""
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = -22050  # Negative frames
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        # Should handle gracefully
        self.assertIsInstance(is_valid, bool)
        
    def test_zero_duration(self):
        """Test with zero duration."""
        mock_info = Mock()
        mock_info.channels = 1
        mock_info.frames = 0  # Zero frames
        
        results = {'errors': [], 'warnings': []}
        is_valid = self.validator._validate_format(mock_info, 22050, results)
        
        self.assertFalse(is_valid)
        self.assertTrue(any('Duration too short' in error for error in results['errors']))


if __name__ == '__main__':
    unittest.main(verbosity=2)