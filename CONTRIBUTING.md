# Contributing to Nano JEPA

Thank you for your interest in contributing to Nano JEPA! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [How to Contribute](#how-to-contribute)
- [Development Setup](#development-setup)
- [Testing](#testing)
- [Code Style](#code-style)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)
- [Suggesting Features](#suggesting-features)

## Code of Conduct

Please be respectful and constructive in all interactions. We welcome contributors of all backgrounds and experience levels.

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/YOUR_USERNAME/nano-jepa.git
   cd nano-jepa
   ```
3. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   pip install pytest  # For testing
   ```
4. Create a branch for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## How to Contribute

### Types of Contributions We Welcome

- **Bug fixes**: Fix issues reported in the issue tracker
- **New features**: Add functionality that aligns with the project's goals
- **Documentation improvements**: Clarify existing docs or add new examples
- **Performance optimizations**: Improve speed or memory efficiency
- **Tests**: Add or improve test coverage
- **Examples**: Create notebooks or scripts demonstrating usage

### Before You Start

1. Check existing issues and pull requests to avoid duplicate work
2. Discuss major changes in an issue before implementing
3. Keep changes focused and atomic (one feature/fix per PR)

## Development Setup

### Running Tests

Run the test suite:

```bash
pytest tests/ -v
```

Run specific test file:

```bash
pytest tests/test_model.py -v
```

Run with coverage:

```bash
pytest tests/ --cov=model --cov-report=html
```

### Quick Test

Verify your setup works:

```bash
python train.py --synthetic --benchmark-steps 10
```

## Code Style

### Python Style

- Follow [PEP 8](https://pep8.org/) guidelines
- Use type hints for function signatures
- Keep functions focused and modular
- Maximum line length: 100 characters

### Documentation

- Write docstrings for all public functions and classes
- Use Google-style docstrings:
  ```python
  def my_function(param1: int, param2: str) -> bool:
      """Short description.
      
      Longer description if needed.
      
      Args:
          param1: Description of param1
          param2: Description of param2
          
      Returns:
          Description of return value
      """
  ```

### Commit Messages

- Use clear, descriptive commit messages
- Start with a verb in present tense ("Add", "Fix", "Improve")
- Reference issues when applicable:
  ```
  Add hybrid masking strategy
  
  Implements block masking for high-res images and random masking
  for low-res to preserve context.
  
  Fixes #42
  ```

## Pull Request Process

1. **Branch**: Create your branch from `main`
2. **Develop**: Make your changes with clear commits
3. **Test**: Ensure all tests pass
4. **Update Docs**: Update README.md if behavior changes
5. **Push**: Push to your fork
6. **PR**: Open a pull request with:
   - Clear title
   - Description of changes
   - Related issue numbers
   - Screenshots/examples if applicable

### PR Checklist

Before submitting your PR, please check:

- [ ] Tests pass locally
- [ ] Code follows style guidelines
- [ ] Documentation is updated
- [ ] Commit messages are clear
- [ ] Changes are focused and atomic

### Review Process

1. Maintainers will review your PR
2. Address any feedback or requested changes
3. Once approved, your PR will be merged

## Reporting Issues

### Bug Reports

When reporting a bug, include:

- **Description**: Clear description of the issue
- **Steps to Reproduce**: Minimal code example
- **Expected Behavior**: What should happen
- **Actual Behavior**: What actually happens
- **Environment**:
  - Python version
  - PyTorch version
  - OS and GPU (if applicable)
  - Error messages/tracebacks

### Example Bug Report

```markdown
**Description**
Training crashes with CUDA OOM error when using batch size 256

**Steps to Reproduce**
```bash
python train.py --data-path ./dataset --batch-size 256 --compile
```

**Expected Behavior**
Training should complete successfully

**Actual Behavior**
CUDA out of memory error at epoch 2

**Environment**
- Python: 3.10
- PyTorch: 2.3.0
- GPU: NVIDIA T4 (16GB)
- OS: Ubuntu 22.04
```

## Suggesting Features

Feature suggestions are welcome! Please:

1. Check existing issues to avoid duplicates
2. Create a new issue with:
   - Clear description of the feature
   - Motivation/use case
   - Proposed implementation (optional)
   - Examples of similar features in other projects (optional)

## Questions?

Feel free to open an issue for questions about:
- How to use specific features
- Best practices for training
- Understanding the architecture
- Contribution guidelines

## Thank You!

Your contributions make Nano JEPA better for everyone. We appreciate your time and effort!
