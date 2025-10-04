# CUDA Device Information Tool

A comprehensive CUDA device information utility written in both C and C++ that provides detailed GPU hardware information, memory specifications, and compute capabilities.

## Overview

This project demonstrates CUDA programming fundamentals by querying and displaying detailed information about NVIDIA GPUs in your system. It includes both C and C++ implementations with identical functionality, making it useful for learning CUDA API usage in different languages

## Features

- **Dual Implementation:** Both C and C++ versions with identical functionality
- **Comprehensive GPU Information:**
    - Device specifications and compute capability
    - Memory information (global, shared, constant)
    - Thread and block limitations
    - Clock rates and performance metrics
- **System Compatibility Checks:** Automatic CUDA installation verification
- **GPU Architecture Detection:** Automatic detection of compute capabilities
- **Performance Benchmarking:** Built-in timing and memory usage monitoring
- **Security Scanning:** Basic code security checks for unsafe functions

## Required

- NVIDIA GPU with CUDA support
- CUDA Toolkit
- GCC/G++ compiler
- Make utility

## Building

```bash
# Build Both Versions
make all

# Build C Version
make c

# Build C++ Version
make cpp
```

## Usage

```bash
# Run C Version
./device_info_c

# Run C++ Version
./device_info_cpp
```

## Project Structure

```
├── src/
│   ├── c/
│   │   ├── main.c           # C version main program
│   │   ├── device_info.c    # C CUDA device functions
│   │   └── device_info.h    # C header file
│   └── cpp/
│       ├── main.cpp         # C++ version main program
│       ├── device_info.cpp  # C++ CUDA device class
│       └── device_info.hpp  # C++ header file
├── build/                   # Compiled object files
├── Makefile                 # Build configuration
└── README.md               # This file
```