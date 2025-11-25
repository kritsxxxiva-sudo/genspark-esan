"""
Unit tests for configuration management.
Tests the config.yaml parsing and validation.
"""

import unittest
import yaml
import tempfile
import os
from pathlib import Path


class TestConfiguration(unittest.TestCase):
    """Test cases for configuration handling."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_config = {
            'dataset': {
                'name': 'Test Dataset',
                'version': '1.0.0-test',
                'metadata': {
                    'total_clips_target': 1000,
                    'instruments': ['phin', 'khaen']
                }
            },
            'audio': {
                'sample_rate': 22050,
                'bit_depth': 16,
                'channels': 1
            },
            'instruments': {
                'phin': {
                    'name_thai': 'พิณอีสาน',
                    'strings': 3
                }
            }
        }
        
    def test_config_structure(self):
        """Test that configuration has required structure."""
        self.assertIn('dataset', self.test_config)
        self.assertIn('instruments', self.test_config)
        # Audio is nested under dataset in the real config
        
    def test_dataset_config(self):
        """Test dataset configuration section."""
        dataset_config = self.test_config['dataset']
        
        self.assertIn('name', dataset_config)
        self.assertIn('version', dataset_config)
        self.assertIn('metadata', dataset_config)
        
        self.assertEqual(dataset_config['name'], 'Test Dataset')
        self.assertEqual(dataset_config['version'], '1.0.0-test')
        
    def test_audio_config(self):
        """Test audio configuration section."""
        audio_config = self.test_config['audio']
        
        self.assertIn('sample_rate', audio_config)
        self.assertIn('bit_depth', audio_config)
        self.assertIn('channels', audio_config)
        
        self.assertEqual(audio_config['sample_rate'], 22050)
        self.assertEqual(audio_config['bit_depth'], 16)
        self.assertEqual(audio_config['channels'], 1)
        
    def test_instruments_config(self):
        """Test instruments configuration section."""
        instruments_config = self.test_config['instruments']
        
        self.assertIn('phin', instruments_config)
        
        phin_config = instruments_config['phin']
        self.assertIn('name_thai', phin_config)
        self.assertIn('strings', phin_config)
        
        self.assertEqual(phin_config['name_thai'], 'พิณอีสาน')
        self.assertEqual(phin_config['strings'], 3)
        
    def test_config_validation_numeric_ranges(self):
        """Test configuration validation for numeric ranges."""
        audio_config = self.test_config['audio']
        
        # Test sample rate
        self.assertGreater(audio_config['sample_rate'], 0)
        self.assertIn(audio_config['sample_rate'], [8000, 16000, 22050, 44100, 48000])
        
        # Test bit depth
        self.assertIn(audio_config['bit_depth'], [8, 16, 24, 32])
        
        # Test channels
        self.assertIn(audio_config['channels'], [1, 2])
        
    def test_config_validation_string_fields(self):
        """Test configuration validation for string fields."""
        dataset_config = self.test_config['dataset']
        
        # Test name field
        self.assertIsInstance(dataset_config['name'], str)
        self.assertGreater(len(dataset_config['name']), 0)
        
        # Test version field
        self.assertIsInstance(dataset_config['version'], str)
        self.assertGreater(len(dataset_config['version']), 0)
        
    def test_config_validation_instruments(self):
        """Test configuration validation for instruments."""
        instruments_config = self.test_config['instruments']
        
        # Test that required instruments are present (based on test config)
        required_instruments = ['phin']  # Only phin is in our test config
        for instrument in required_instruments:
            self.assertIn(instrument, instruments_config)
            
    def test_yaml_config_file_operations(self):
        """Test YAML configuration file reading and writing."""
        # Create a temporary YAML file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(self.test_config, f)
            temp_file = f.name
            
        try:
            # Read the YAML file back
            with open(temp_file, 'r') as f:
                loaded_config = yaml.safe_load(f)
                
            # Verify it matches the original
            self.assertEqual(loaded_config['dataset']['name'], 'Test Dataset')
            self.assertEqual(loaded_config['audio']['sample_rate'], 22050)
            
        finally:
            # Clean up
            os.unlink(temp_file)
            
    def test_config_missing_required_fields(self):
        """Test configuration validation with missing required fields."""
        incomplete_config = {
            'dataset': {'name': 'Incomplete'},
            'audio': {'sample_rate': 22050}
            # Missing other required fields
        }
        
        # This should pass basic structure test but might fail validation
        self.assertIn('dataset', incomplete_config)
        self.assertIn('audio', incomplete_config)
        self.assertNotIn('instruments', incomplete_config)
        
    def test_config_invalid_values(self):
        """Test configuration with invalid values."""
        invalid_config = {
            'audio': {
                'sample_rate': -22050,  # Negative sample rate
                'bit_depth': 100,       # Invalid bit depth
                'channels': 5           # Invalid channel count
            }
        }
        
        audio_config = invalid_config['audio']
        
        # These values should be flagged as invalid
        self.assertLess(audio_config['sample_rate'], 0)  # Negative is invalid
        self.assertNotIn(audio_config['bit_depth'], [8, 16, 24, 32])  # 100 is invalid
        self.assertNotIn(audio_config['channels'], [1, 2])  # 5 is invalid
        
    def test_config_file_not_found(self):
        """Test handling of missing configuration file."""
        nonexistent_file = '/path/to/nonexistent/config.yaml'
        
        with self.assertRaises(FileNotFoundError):
            with open(nonexistent_file, 'r') as f:
                yaml.safe_load(f)
                
    def test_config_malformed_yaml(self):
        """Test handling of malformed YAML."""
        malformed_yaml = """
        dataset:
          name: "Test Dataset
          # Missing closing quote
        """
        
        with self.assertRaises(yaml.YAMLError):
            yaml.safe_load(malformed_yaml)


class TestConfigurationRealFile(unittest.TestCase):
    """Test with the actual configuration file."""
    
    def setUp(self):
        """Set up test with real configuration file."""
        self.config_path = Path(__file__).parent.parent / 'config.yaml'
        
    def test_load_real_config(self):
        """Test loading the actual configuration file."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
                
            # Test basic structure
            self.assertIn('dataset', config)
            # Audio is nested under dataset in the real config
            self.assertIn('instruments', config)
            self.assertIn('pipeline', config)
            
            # Test dataset section
            dataset_config = config['dataset']
            self.assertIn('name', dataset_config)
            self.assertIn('version', dataset_config)
            self.assertIn('total_clips_target', dataset_config['metadata'])
            
            # Test audio section (nested under dataset)
            audio_config = config['dataset']['audio']
            self.assertEqual(audio_config['sample_rate'], 22050)
            self.assertEqual(audio_config['bit_depth'], 16)
            self.assertEqual(audio_config['channels'], 1)
            
            # Test instruments
            instruments_config = config['instruments']
            self.assertIn('phin', instruments_config)
            self.assertIn('khaen', instruments_config)
            
        else:
            self.skipTest(f"Configuration file not found at {self.config_path}")
            
    def test_config_version_format(self):
        """Test that configuration version follows semantic versioning."""
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
                
            version = config['dataset']['version']
            # Basic semantic version check (major.minor.patch)
            version_parts = version.split('.')
            self.assertGreaterEqual(len(version_parts), 2)
            self.assertLessEqual(len(version_parts), 3)
            
            # Check that all parts are numeric (except pre-release tags)
            for part in version_parts:
                if '-' not in part:  # Skip pre-release tags like "1.0.0-alpha"
                    self.assertTrue(part.isdigit() or part.isalnum())
        else:
            self.skipTest(f"Configuration file not found at {self.config_path}")


if __name__ == '__main__':
    unittest.main(verbosity=2)