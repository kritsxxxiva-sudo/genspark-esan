#!/usr/bin/env python3
"""
Test runner for Isan Traditional Music MIR Dataset

This script runs all unit tests and provides a comprehensive test report.
"""

import sys
import os
import unittest
import argparse
import traceback
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Add the scripts directory to the path
scripts_path = project_root / 'scripts'
sys.path.insert(0, str(scripts_path))


def run_tests(test_pattern='test_*.py', verbosity=2, failfast=False):
    """
    Run all tests matching the given pattern.
    
    Args:
        test_pattern: Pattern for test files to run
        verbosity: Test output verbosity level
        failfast: Stop on first test failure
        
    Returns:
        Test result object
    """
    # Discover tests in the current directory
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover(
        start_dir=str(Path(__file__).parent),
        pattern=test_pattern
    )
    
    # Create test runner
    test_runner = unittest.TextTestRunner(
        verbosity=verbosity,
        failfast=failfast
    )
    
    # Run tests
    result = test_runner.run(test_suite)
    return result


def run_specific_test(test_name, verbosity=2):
    """
    Run a specific test class or method.
    
    Args:
        test_name: Name of test class or method (e.g., 'TestAudioValidator.test_init')
        verbosity: Test output verbosity level
        
    Returns:
        Test result object
    """
    test_loader = unittest.TestLoader()
    
    try:
        # Try to load as a specific test
        test_suite = test_loader.loadTestsFromName(test_name)
    except AttributeError:
        print(f"❌ Test '{test_name}' not found")
        return None
        
    test_runner = unittest.TextTestRunner(verbosity=verbosity)
    result = test_runner.run(test_suite)
    return result


def check_dependencies():
    """
    Check which dependencies are available and which are missing.
    
    Returns:
        Dictionary with 'available' and 'missing' keys
    """
    dependencies = {
        'numpy': 'Core numerical computing',
        'scipy': 'Scientific computing',
        'pandas': 'Data manipulation',
        'librosa': 'Audio processing',
        'soundfile': 'Audio I/O',
        'pyaudio': 'Audio I/O',
        'torch': 'Machine learning',
        'scikit-learn': 'Machine learning',
        'matplotlib': 'Visualization',
        'seaborn': 'Visualization',
        'streamlit': 'Dashboard',
        'pyyaml': 'Configuration',
        'requests': 'HTTP requests',
        'airflow': 'Workflow orchestration',
        'music21': 'Music theory',
        'mir_eval': 'MIR evaluation'
    }
    
    available = {}
    missing = {}
    
    for module, description in dependencies.items():
        try:
            __import__(module)
            available[module] = description
        except ImportError:
            missing[module] = description
            
    return {'available': available, 'missing': missing}


def print_dependency_report(dependencies):
    """
    Print a formatted dependency report.
    
    Args:
        dependencies: Dictionary from check_dependencies()
    """
    print("\n" + "="*60)
    print("📦 DEPENDENCY REPORT")
    print("="*60)
    
    if dependencies['available']:
        print("\n✅ AVAILABLE DEPENDENCIES:")
        for module, description in dependencies['available'].items():
            print(f"  ✓ {module:<15} - {description}")
            
    if dependencies['missing']:
        print("\n❌ MISSING DEPENDENCIES:")
        for module, description in dependencies['missing'].items():
            print(f"  ✗ {module:<15} - {description}")
            
    print("\n" + "="*60)


def print_test_summary(result):
    """
    Print a formatted test summary.
    
    Args:
        result: Test result object
    """
    if result is None:
        return
        
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    
    if result.failures:
        print("\n❌ FAILURES:")
        for test, traceback in result.failures:
            print(f"  ✗ {test}")
            
    if result.errors:
        print("\n❌ ERRORS:")
        for test, traceback in result.errors:
            print(f"  ✗ {test}")
            
    print("\n" + "="*60)


def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description='Run tests for Isan Music MIR Dataset')
    parser.add_argument('--pattern', '-p', default='test_*.py',
                        help='Test file pattern (default: test_*.py)')
    parser.add_argument('--test', '-t', help='Run specific test (e.g., TestAudioValidator)')
    parser.add_argument('--verbosity', '-v', type=int, default=2,
                        help='Test verbosity level (default: 2)')
    parser.add_argument('--failfast', '-f', action='store_true',
                        help='Stop on first test failure')
    parser.add_argument('--check-deps', action='store_true',
                        help='Check dependencies and exit')
    
    args = parser.parse_args()
    
    # Check dependencies if requested
    if args.check_deps:
        deps = check_dependencies()
        print_dependency_report(deps)
        return
    
    print("🧪 ISAN TRADITIONAL MUSIC MIR DATASET - TEST RUNNER")
    print("="*60)
    
    # Check dependencies first
    deps = check_dependencies()
    print_dependency_report(deps)
    
    # Run tests
    try:
        if args.test:
            print(f"\n🔍 Running specific test: {args.test}")
            result = run_specific_test(args.test, args.verbosity)
        else:
            print(f"\n🔍 Running tests with pattern: {args.pattern}")
            result = run_tests(args.pattern, args.verbosity, args.failfast)
            
        # Print summary
        print_test_summary(result)
        
        # Exit with appropriate code
        if result and result.wasSuccessful():
            sys.exit(0)
        else:
            sys.exit(1)
            
    except Exception as e:
        print(f"\n❌ Test runner failed: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()