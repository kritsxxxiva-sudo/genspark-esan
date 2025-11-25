#!/usr/bin/env python3
"""
Test script for Isan Traditional Music MIR Dataset Audio Processing Pipeline

Tests the complete audio processing workflow:
1. Audio validation
2. Audio normalization
3. Feature extraction
4. Quality checking
"""

import os
import sys
import logging
import numpy as np

# Add scripts to path
sys.path.append('/home/user/webapp/scripts')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_audio_validator():
    """Test audio validation module."""
    logger.info("Testing audio validator...")
    
    try:
        from validation.audio_validator import AudioValidator
        
        validator = AudioValidator(
            sample_rate=22050,
            bit_depth=16,
            channels=1,
            min_duration=3.0,
            max_duration=60.0,
            min_snr=30.0
        )
        
        # Test validation of a sample file
        test_file = '/home/user/webapp/data/raw/phin/phin_sample_001_10.4s.wav'
        if os.path.exists(test_file):
            results = validator.validate_file(test_file)
            logger.info(f"✓ Audio validator working: {len(results)} validation checks passed")
            return True
        else:
            logger.warning(f"Test file not found: {test_file}")
            return False
            
    except Exception as e:
        logger.error(f"✗ Audio validator test failed: {e}")
        return False

def test_audio_normalizer():
    """Test audio normalization module."""
    logger.info("Testing audio normalizer...")
    
    try:
        from normalization.audio_normalizer import AudioNormalizer
        
        normalizer = AudioNormalizer(
            target_sr=22050,
            target_lufs=-23.0,
            trim_silence=True
        )
        
        # Test normalization of a sample file
        input_file = '/home/user/webapp/data/raw/phin/phin_sample_001_10.4s.wav'
        output_file = '/tmp/test_normalized.wav'
        
        if os.path.exists(input_file):
            success = normalizer.process_file(input_file, output_file)
            if success and os.path.exists(output_file):
                logger.info("✓ Audio normalizer working: file processed successfully")
                # Clean up
                os.remove(output_file)
                return True
            else:
                logger.error("✗ Audio normalization failed")
                return False
        else:
            logger.warning(f"Test file not found: {input_file}")
            return False
            
    except Exception as e:
        logger.error(f"✗ Audio normalizer test failed: {e}")
        return False

def test_feature_extractor():
    """Test feature extraction module."""
    logger.info("Testing feature extractor...")
    
    try:
        from feature_extraction.extract_mfcc import MFCCExtractor
        
        extractor = MFCCExtractor(
            n_mfcc=40,
            hop_length=512,
            n_fft=2048
        )
        
        # Test feature extraction from a sample file
        test_file = '/home/user/webapp/data/raw/phin/phin_sample_001_10.4s.wav'
        if os.path.exists(test_file):
            features = extractor.extract_all_features(test_file)
            logger.info(f"✓ Feature extractor working: extracted {len(features)} features")
            logger.info(f"  - MFCC shape: {features['mfcc'].shape}")
            logger.info(f"  - Duration: {features['duration']:.2f}s")
            return True
        else:
            logger.warning(f"Test file not found: {test_file}")
            return False
            
    except Exception as e:
        logger.error(f"✗ Feature extractor test failed: {e}")
        return False

def test_quality_checker():
    """Test quality checker module."""
    logger.info("Testing quality checker...")
    
    try:
        from validation.quality_checker import QualityChecker
        
        checker = QualityChecker()
        
        # Test quality analysis of a sample file
        test_file = '/home/user/webapp/data/raw/phin/phin_sample_001_10.4s.wav'
        if os.path.exists(test_file):
            audio_info = checker.get_audio_info(test_file)
            logger.info(f"✓ Quality checker working:")
            logger.info(f"  - Duration: {audio_info['duration']:.2f}s")
            logger.info(f"  - Sample rate: {audio_info['sample_rate']} Hz")
            logger.info(f"  - Quality score: {audio_info['quality_score']:.2f}")
            return True
        else:
            logger.warning(f"Test file not found: {test_file}")
            return False
            
    except Exception as e:
        logger.error(f"✗ Quality checker test failed: {e}")
        return False

def test_complete_pipeline():
    """Test the complete audio processing pipeline."""
    logger.info("Testing complete audio processing pipeline...")
    
    try:
        # Test with a single instrument type
        instrument = 'phin'
        raw_dir = f'/home/user/webapp/data/raw/{instrument}'
        processed_dir = f'/home/user/webapp/data/processed/{instrument}'
        features_dir = f'/home/user/webapp/data/features/{instrument}'
        
        # Create directories
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(features_dir, exist_ok=True)
        
        # Test normalization
        from normalization.audio_normalizer import AudioNormalizer
        normalizer = AudioNormalizer()
        processed_files = normalizer.process_directory(raw_dir, processed_dir)
        logger.info(f"✓ Normalized {len(processed_files)} files")
        
        # Test feature extraction
        from feature_extraction.extract_mfcc import MFCCExtractor
        extractor = MFCCExtractor()
        feature_files = extractor.extract_directory(processed_dir, features_dir)
        logger.info(f"✓ Extracted features from {len(feature_files)} files")
        
        # Test quality checking
        from validation.quality_checker import QualityChecker
        checker = QualityChecker()
        quality_stats = checker.check_directory_quality(processed_dir)
        logger.info(f"✓ Quality check completed: {quality_stats['total_files']} files analyzed")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Complete pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    logger.info("Starting Isan Traditional Music MIR Dataset Audio Processing Tests")
    logger.info("=" * 70)
    
    tests = [
        ("Audio Validator", test_audio_validator),
        ("Audio Normalizer", test_audio_normalizer),
        ("Feature Extractor", test_feature_extractor),
        ("Quality Checker", test_quality_checker),
        ("Complete Pipeline", test_complete_pipeline)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results[test_name] = result
            logger.info(f"{test_name}: {'PASSED' if result else 'FAILED'}")
        except Exception as e:
            logger.error(f"{test_name}: FAILED with exception: {e}")
            results[test_name] = False
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("TEST RESULTS SUMMARY")
    logger.info("=" * 70)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        logger.info(f"{test_name:20} : {status}")
    
    logger.info(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Audio processing pipeline is ready.")
    else:
        logger.warning(f"⚠️  {total - passed} tests failed. Check the logs above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)