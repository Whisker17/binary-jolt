#!/usr/bin/env python3
"""Inventory-derived Binary Jolt duplex costs; offline trace cross-check.

The trace is a historical independent oracle, never the input to inventory_counts().
P records are instrumentation; S is one eight-byte squeeze. The frozen
comparison starts at the preamble, as does the supplied replay.py.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib

RATE = 128
COST_MODEL_VERSION = 2
TRACE_SHA256 = '114bf9240dc941820616e1eb72790a470002b0842bfb8eeab412ac2fd4f2c132'
TRACE_RLE = 'T:32:1 W:32:1 P:0:1 W:32:3 P:0:1 T:32:1 W:32:2 P:0:1 W:32:3 P:0:1 W:32:4 P:0:1 W:32:3 P:0:1 W:32:3 P:0:1 W:32:4 P:0:1 W:32:2 T:32:1 P:0:1 B:0:1 T:32:1 B:8:1 W:32:1 T:32:1 P:0:1 B:32:1 T:32:1 W:32:1 P:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:8 D:0:1 S:0:4 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:3 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:11 L:0:1 B:16:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:9 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:5 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 S:0:1 P:0:1 S:0:5 T:32:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 S:0:1 P:0:1 S:0:3 L:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:3 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:3 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:16 L:0:1 B:16:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 S:0:1 P:0:1 S:0:15 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 S:0:1 P:0:1 S:0:5 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16:4 P:0:1 B:16:2 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 P:0:1 L:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 L:0:1 B:16:1 L:0:1 P:0:1 B:16:1 S:0:1 P:0:1 S:0:15 T:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:14 T:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:12 T:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:16384:1 P:0:120 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:17 P:0:1 S:0:6 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1 T:32:1 B:32:1 D:0:1 S:0:1 P:0:1 S:0:3 G:0:1 N:0:1 L:0:1 W:32:1 S:0:1 P:0:1 S:0:1'

class Sponge:
    def __init__(self):
        self.a, self.s, self.calls, self.bytes = 0, RATE, 0, 0
    def absorb(self, n):
        if not n:
            return
        self.s = RATE
        self.bytes += n
        while n:
            if self.a == RATE:
                self.calls += 1
                self.a = 0
            take = min(n, RATE - self.a)
            self.a += take
            n -= take
    def squeeze(self, n):
        assert n % 8 == 0
        if not n:
            return
        self.a = 0
        while n:
            if self.s == RATE:
                self.calls += 1
                self.s = 0
            take = min(n, RATE - self.s)
            self.s += take
            n -= take

@dataclass(frozen=True)
class Message:
    stage: str
    name: str
    kind: str
    count: int = 1
    legacy: str = ''
    bound: int = 0


def round_messages(stage, name, count, bound=None, legacy=''):
    """One scheduled-width payload, including zero tails and no count word."""
    if bound is None:
        bound = count
    return [Message(stage, name, 'Round', count, legacy, bound)]

# Historical Looped public rv64i stored lengths at t=22. The positional
# degree bounds come from the schedule, including its retained zero tails.
ROUND_LENGTHS = ((3,)*30, (2,)*10, (2,)*17, (5,)*22,
                 (1,2)+(3,)*37, (4,3)+(4,)*20, (2,)*12,
                 (4,)*2+(5,)*6+(6,)*14)
BATCHES = ('spartan.outer','spartan.inner','router.slots','router.cycles',
           'memory.read','memory.value','memory.bytecode','reduce.cycles')

def inc_link_present(families):
    """A positive capacity includes a singleton at logical height one."""
    return any(f['capacity']>0 and 'Inc' in f['pulls'] for f in families)


def reduction_coefficients(families=(), chunks=None):
    """The reduce.cycles squeeze phase. chunks=None is the recorded (pre-change) protocol, with
    the DirectColumns coefficient; an integer N_ch is the one-lane mirror protocol: five
    BitsReduction coefficients, c.IncLink when present, c.Read and c.Val, then the N_ch
    ChunkMirror coefficients mu_c in chunk order."""
    out=[Message('reduce','BitsReduction coefficients','FieldChallenge',6 if chunks is None else 5)]
    if inc_link_present(families):
        out.append(Message('reduce','c.IncLink','FieldChallenge'))
    out.append(Message('reduce','RamRaProduct coefficients','FieldChallenge',2))
    if chunks is not None:
        out.append(Message('reduce','ChunkMirror coefficients','FieldChallenge',chunks))
    return out


def consumer_inventory(configuration, capacities, other_producers=(), *, m_counts=()):
    try:
        from .binary_jolt_configuration_counts import (configuration as config,
            bytecode_coefficients,consumer_producers)
    except ImportError:
        from binary_jolt_configuration_counts import (configuration as config,
            bytecode_coefficients,consumer_producers)
    c=config(configuration)
    producers = consumer_producers(c, capacities, m_counts, link_producers=other_producers)
    return ([Message('memory' if p[0].startswith('Registers') else 'router', str(p), 'Fields128')
             for p in producers]
            +[Message('memory',name,'FieldChallenge')
              for name in bytecode_coefficients(c,capacities,m_counts)])


def image_batch(m):
    out=[Message('memory','image_eval','Fields128'),
         Message('memory','memory.image batching','FieldChallenge')]
    for j in range(m):
        out.extend(round_messages('memory', f'image round {j}', 2))
        out.extend((Message('memory',f'image nonce {j}','PowNonce'),
                    Message('memory',f'image challenge {j}','FieldChallenge')))
    out.append(Message('memory','image columns','Fields128',256))
    return out


def growth_entry(width):
    return [Message('open','column coefficients','FieldChallenge',width),
            Message('open','open.columns batching','FieldChallenge')]


def phase_entries(kind, width=8, families=(), chunks=None):
    """Conditional inventory fragments; native coefficient counts are bound.

    These are the sheet/column and bridge rows of the transcript spec.
    The surrounding stage, preceding values and subsequent WHIR body are
    supplied by the complete workload inventory.
    """
    out = []
    stage = 'reduce' if kind == 'static-columns' else 'open'
    def draw(name, count=1): out.append(Message(stage, name, 'FieldChallenge', count))
    if kind == 'trace-columns':
        if width < 8: raise ValueError(width)
        for i in range(width - 8):
            draw('pi_' + str(i))
        draw('rho', 8)
    elif kind == 'static-columns':
        if width != 8: raise ValueError(width)
        draw('rho_B', 8)
        out.extend(reduction_coefficients(families, chunks))
    elif kind in ('static-bridge', 'joined-bridge'):
        # One bridge phase with an image face: alpha_B, alpha_I, lambda_S; the joined bridge
        # first draws alpha_T and gamma_0 for a Johnson trace level 0.
        out.append(Message(stage, 'bridge nonce', 'PowNonce'))
        draw('bridge', 3 if kind == 'static-bridge' else 5)
    else: raise ValueError(kind)
    return out


# The same workload after the one-lane mirror change.
# spartan.outer has 6 + t rounds, router.slots draws c.LaneA and c.LaneB, and reduce.cycles
# adds ChunkMirror and its N_ch coefficients. The remaining batches retain their recorded lengths.
MIRROR_BATCHES = ('spartan.outer','router.slots','router.cycles','memory.read','memory.value',
                  'memory.bytecode','reduce.cycles')


def workload_chunks(b=12, a=17):
    """N_ch = d_bytecode + d_ram + 2 of the workload, from the Rust chunk rule."""
    try:
        from .binary_jolt_ra_layout import rust_chunk_widths
    except ImportError:
        from binary_jolt_ra_layout import rust_chunk_widths
    bytecode, ram = rust_chunk_widths(b, a)
    return len(bytecode) + len(ram) + 2


def inventory(t=22, b=12, a=17, m_F=4, n_I=10, w=8, *, mirror=False, chunks=None):
    """The Looped public workload. mirror=False is the recorded protocol that the frozen trace
    replays; mirror=True applies the one-lane change to the same workload."""
    if (t,b,a,m_F,n_I,w) != (22,12,17,4,10,8):
        raise ValueError("provide a workload coefficient-shape inventory for this geometry")
    assert tuple(map(len, ROUND_LENGTHS)) == (8+t,n_I,17,t,a+t,t,b,t)
    if mirror:
        chunks = workload_chunks(b, a) if chunks is None else chunks
        batches = MIRROR_BATCHES
        lengths = ((3,)*(6+t),) + ROUND_LENGTHS[2:]
        bounds = (3,2,5,3,4,2,6)
        members = (1,1,5,3,2,1,4)
        outputs = (3,5,18,7,4,1,1<<w)
    else:
        batches, lengths, bounds = BATCHES, ROUND_LENGTHS, (3,2,2,5,3,4,2,6)
        members = (2,1,1,5,3,2,1,3)
        outputs = (6,2,5,18,7,4,1,1<<w)
    out = []
    stage = 'commit'
    def add(name, kind, count=1, legacy='', bound=0):
        out.append(Message(stage, name, kind, count, legacy, bound))
    def fields(name, n): add(name, 'Fields128', n, 'labeled-fields')
    def draw(name, n=1, grind=False):
        if grind: add(name + ' nonce', 'PowNonce')
        add(name, 'FieldChallenge', n)
    add('params', 'Word', 4, 'group')
    add('entry_pc and MemoryLayout', 'Word', 19, 'group')
    add('inputs', 'PaddedBytes', 0, 'bytes-label')
    add('outputs', 'PaddedBytes', 8, 'bytes-label')
    add('panic', 'Word', legacy='word')
    add('program digest', 'Digest256', legacy='bytes-label')
    add('final_pc', 'Word', legacy='group')
    add('trace root', 'Digest256', legacy='bytes-label')
    for i, batch in enumerate(batches):
        stage = batch.split('.')[0]
        if batch == 'spartan.outer':
            if mirror:
                draw('tau',6+t,True)
            else:
                draw('tau F2',8+t,True); draw('tau F128',m_F+t,True)
        if batch == 'spartan.inner': draw('matrix coefficients',6)
        if batch == 'router.slots' and mirror: draw('lane coefficients',2)
        if batch == 'memory.read':
            draw('tau output',a,True); draw('read coefficients',3)
        if batch == 'memory.value': draw('value coefficients',2)
        if batch == 'memory.bytecode': draw('bytecode coefficients',17)
        if batch == 'reduce.cycles': out.extend(reduction_coefficients((), chunks if mirror else None))
        draw(batch+' batching',members[i])
        for j,n in enumerate(lengths[i]):
            out.extend(round_messages(stage, batch+f' round {j}', n, bounds[i]))
            draw(batch+f' challenge {j}',1,True)
        fields(batch+' outputs',outputs[i])
    stage='open'
    out.extend(phase_entries('trace-columns', w))
    add('legacy bridge label','LegacyLabel')
    draw('bridge',1,True)
    for level,(k,q) in enumerate(((5,268),(4,125),(4,116))):
        if level:
            add('legacy batch label','LegacyLabel')
            draw('lambda',1,True)
        for j in range(k):
            out.extend(round_messages(stage, f'WHIR {level} fold {j}', 2,
                                      legacy='whir-fields'))
            draw('fold challenge',1,True)
        if level<2: add('root','Digest256',legacy='bytes-label')
        else: add('final coefficients','Fields128',1024,'whir-fields')
        # Four u32 positions per FieldChallenge; ignored suffix is fixed.
        draw('positions',(q+3)//4,True)
    for j in range(10):
        out.extend(round_messages(stage, f'closing {j}', 2,
                                  legacy='whir-fields'))
        draw('closing challenge',1,True)
    return out

# ---------------------------------------------------------------- proof size after the mirror change

def _modules():
    try:
        from . import binary_jolt_composition_bound as C, binary_jolt_grinding_ledger as L
        from . import binary_jolt_configuration_counts as CF
    except ImportError:
        import binary_jolt_composition_bound as C, binary_jolt_grinding_ledger as L
        import binary_jolt_configuration_counts as CF
    return C, L, CF


def native_batches(t, b, a, mirror=True):
    """(name, rounds, degree) of protocol section 5, without memory.image."""
    C, L, _ = _modules()
    entries = L.front_end_entries(t, b, a)
    if mirror:
        return tuple((name, n, d) for _, name, n, d in C.native_batches(C.mirror_entries(entries)))
    names = ('spartan.outer', 'spartan.inner') + C.BATCH_NAMES[1:]
    return tuple((name, n, d) for name, (_, n, d) in zip(names, [e for e in entries if e[0] == 'rounds']))


def handoff_values(configuration, mode='committed', mirror=True):
    """Native values sent before C with empty families. The mirror protocol removes five
    handoff values. Committed mode includes image_eval."""
    _, _, CF = _modules()
    c = CF.configuration(configuration)
    return CF.front_end_values(c)['handoff'] - 5 * mirror - (mode != 'committed')


def proof_elements(configuration='rv64i_zicclsm', mode='committed', t=22, b=20, a=20, m=2,
                   mirror=True):
    """F128 elements of a native proof with empty families (protocol Performance).

    A round of degree D sends D coefficients. Committed mode sends C, C_image and
    C_bytecode (256 per static sheet) and runs memory.image (2 log M elements).
    Public mode sends C."""
    _, _, CF = _modules()
    c = CF.configuration(configuration)
    rounds = sum(n * d for _, n, d in native_batches(t, b, a, mirror))
    if mode == 'committed':
        rounds += 2 * m
        columns = 256 + 256 + 256 * c.sheets
    else:
        columns = 256
    handoff = handoff_values(configuration, mode, mirror)
    return dict(rounds=rounds, handoff=handoff, columns=columns,
                elements=rounds + handoff + columns, bytes=16 * (rounds + handoff + columns))


def reference_report():
    rows = {}
    for configuration in ('rv64i_zicclsm', 'rv64i'):
        for mode in ('committed', 'public'):
            for mirror in (True, False):
                rows[configuration, mode, mirror] = proof_elements(configuration, mode, mirror=mirror)
    return rows


def legacy_events(messages):
    ev=[]
    def add(k,n=0): ev.append((k,n))
    def squeeze(n): ev.extend([('S',0)]*n)
    for m in messages:
        k,n=m.kind,m.count
        # The frozen trace includes every native batch input and the verifier's
        # 256 locally evaluated public bytecode columns.
        if k=='FieldChallenge' and m.name.endswith(' batching'):
            for _ in range(n): add('L'); add('B',16)
        if m.name=='memory.bytecode outputs':
            n += 256
        if k=='RoundCount': continue
        if k=='LegacyLabel': add('T',32)
        elif k=='Word':
            if m.legacy=='group': add('T',32)
            # The frozen trace predates the 18-word layout in transcript.rs.
            if m.name=='entry_pc and MemoryLayout': n=21
            for _ in range(n): add('W',32)
        elif k in ('PaddedBytes','Digest256'):
            add('T',32); add('B',n if k=='PaddedBytes' else 32)
        elif k=='Fields128':
            if m.legacy=='labeled-fields':
                for _ in range(n): add('L'); add('B',16)
            else: add('T',32); add('B',16*n)
        elif k=='Round':
            add('T',32)
            if m.legacy=='whir-fields': add('B',16*n)
            else:
                for _ in range(n): add('B',16)
        elif k=='PowNonce':
            add('D'); squeeze(4); add('G'); add('N'); add('L'); add('W',32)
        elif k=='FieldChallenge': squeeze(2*n)
        else: raise ValueError(k)
    return ev

def replay(ev, positional=False):
    sp=Sponge(); predicates=0; skip=0; i=0
    if positional: sp.absorb(32)
    while i<len(ev):
        k,n=ev[i]; i+=1
        if k=='P': continue
        if not positional:
            if k=='S': sp.squeeze(8)
            elif k=='L': sp.absorb(41)
            elif k in 'TWB': sp.absorb(9+n)
            elif k=='G': predicates+=1
            continue
        if k=='D': skip=4
        elif k=='S':
            if skip: skip-=1
            else: sp.squeeze(8)
        elif k=='N':
            assert ev[i:i+2]==[('L',0),('W',32)]
            i+=2; sp.absorb(8); sp.squeeze(8)
        elif k=='W': sp.absorb(8)
        elif k=='B': sp.absorb(n if n in (8,16,32) else 8+8*((n+7)//8))
    return sp.calls,predicates

def inventory_counts(messages=None, session=True):
    sp=Sponge()
    if session: sp.absorb(32) # SHAKE128-derived session id
    rows={}; sites=0
    for m in inventory() if messages is None else messages:
        before=sp.calls
        k,n=m.kind,m.count
        if k=='RoundCount': sp.absorb(8)
        elif k=='Word': sp.absorb(8*n)
        elif k=='Digest256': sp.absorb(32)
        elif k=='PaddedBytes': sp.absorb(8+8*((n+7)//8))
        elif k=='Fields128': sp.absorb(16*n)
        elif k=='Round': sp.absorb(16*m.bound)
        elif k=='PowNonce': sp.absorb(8); sp.squeeze(8); sites+=1
        elif k=='FieldChallenge': sp.squeeze(16*n)
        elif k!='LegacyLabel': raise ValueError(k)
        rows[m.stage]=rows.get(m.stage,0)+sp.calls-before
    return sp.calls,rows,sites,sp.bytes


def looped_inventory_summary(mirror=False):
    messages = inventory(mirror=mirror)
    calls, stages, sites, absorbed = inventory_counts(messages)
    words = Counter(m.stage for m in messages if m.kind=='RoundCount')
    before = inventory_counts([m for m in messages if m.kind!='RoundCount'])
    return dict(round_count_words=sum(words.values()),
                front_end_round_count_words=sum(n for stage,n in words.items() if stage!='open'),
                whir_round_count_words=words['open'],
                round_count_absorbed_bytes=absorbed-before[3],
                absorbed_bytes_before_counts=before[3], absorbed_bytes=absorbed,
                direct_wire_count_bytes=0, permutations=calls,
                stage_permutations=stages, nonce_sites=sites)

def frozen_trace():
    ev=[]
    for token in TRACE_RLE.split():
        k,n,count=token.split(':')
        ev.extend([(k,int(n))]*int(count))
    raw=''.join(f'{k} {n}\n' for k,n in ev).encode()
    assert hashlib.sha256(raw).hexdigest()==TRACE_SHA256
    return ev

def conditional_check():
    pulling=({'capacity':4,'pulls':('Rs1','Inc')},)
    empty=({'capacity':0,'pulls':('Rs1','Inc')},)
    no_inc=({'capacity':4,'pulls':('Rs1',)},)
    inc=reduction_coefficients(pulling)
    assert [(m.name,m.count) for m in inc]==[
        ('BitsReduction coefficients',6),('c.IncLink',1),('RamRaProduct coefficients',2)]
    assert sum(m.count for m in inc)==9
    assert all(m.name!='c.IncLink' for m in reduction_coefficients(empty)+reduction_coefficients(no_inc))
    inc_phase=phase_entries('static-columns',8,pulling)
    assert sum(m.count for m in inc_phase if m.kind=='FieldChallenge')==17
    assert inventory_counts(inc_phase,False)[0]==3
    # A public reduction crosses the duplex rate only when IncLink adds
    # the ninth field, so omission also fails a permutation-count check.
    assert inventory_counts(reduction_coefficients(pulling),False)[0]==2
    assert inventory_counts(reduction_coefficients(empty),False)[0]==1
    # Mirror reduce.cycles squeeze: 5 BitsReduction (DirectColumns retired), IncLink when
    # present, RamRaProduct, then the N_ch ChunkMirror coefficients mu_c.
    mirror=reduction_coefficients(pulling,chunks=9)
    assert [(m.name,m.count) for m in mirror]==[
        ('BitsReduction coefficients',5),('c.IncLink',1),('RamRaProduct coefficients',2),
        ('ChunkMirror coefficients',9)]
    assert [m.name for m in reduction_coefficients(empty,chunks=9)]==[
        'BitsReduction coefficients','RamRaProduct coefficients','ChunkMirror coefficients']
    assert inventory_counts(mirror,False)[0]==3
    _, _, CF = _modules()
    top=CF.ALL_ON
    full={kind:{2:(4,1),3:0}.get(kind,4) for _,kind in CF.configuration(top).families}
    m_counts=(16,)
    zero_straddles={**full, 9:0, 10:0}
    all_empty={**dict.fromkeys(full,0), 2:(0,0)}
    inventories=[
        consumer_inventory(top,e,m_counts=counts)
        for e,counts in ((full,m_counts),(full,()),(zero_straddles,m_counts),(all_empty,()))
    ]
    def draws(ms):return [m.name for m in ms if m.kind=='FieldChallenge']
    assert [len(draws(ms)) for ms in inventories]==[25,25,24,19]
    assert draws(inventories[0])[-8:]==[
        'Exit','Advice','Pair','Rs1Reflected','Rs2Reflected','RdReadReflected','RdWriteReflected','KindCode']
    assert draws(inventories[2])==draws(inventories[0])[:-1]
    assert draws(inventories[3])==draws(inventories[2])[:-5]
    # One advice family empty: the others still produce Advice(r_3), so no draw changes.
    assert draws(inventories[1])==draws(inventories[0])
    assert all(not any(name=='Tag' or name.startswith('IsLane') for name in draws(ms))
               for ms in inventories)
    # Empty families fix Advice to zero.
    assert [sum(m.kind=='Fields128' for m in ms) for ms in inventories]==[8,8,7,1]
    aliases=(('LinkCycle_1','inc_link'),)*2
    alias_inventory=consumer_inventory(top,full,aliases,m_counts=m_counts)
    assert sum(m.name==str(aliases[0]) for m in alias_inventory)==1
    assert sum(m.name=='image_eval' for m in image_batch(2))==1
    assert image_batch(2)[-1].count==256
    growth=growth_entry(512)
    assert [(m.kind,m.count) for m in growth]==[('FieldChallenge',512),('FieldChallenge',1)]
    assert inventory_counts(growth,False)==(65, {'open':65}, 0, 0)
    print('PASS: IncLink, active consumers, straddle projection order, producer aliases, image input and growth batching')


def check():
    conditional_check()
    trace=frozen_trace()
    generated=legacy_events(inventory())
    filtered=[e for e in trace if e[0]!='P']
    assert generated==filtered, next(((i,a,b) for i,(a,b) in enumerate(zip(generated,filtered)) if a!=b), (len(generated),len(filtered)))
    assert replay(generated)==(942,206)
    assert replay(trace,True)==(440,0)
    result=inventory_counts()
    assert result==(402,dict(commit=2,spartan=49,router=43,memory=80,reduce=55,open=173),206,33776)
    assert sum(result[1].values())==result[0]
    counted=looped_inventory_summary()
    assert counted['front_end_round_count_words']==0
    assert counted['whir_round_count_words']==0
    assert counted['round_count_words']==0
    assert counted['round_count_absorbed_bytes']==0
    assert counted['absorbed_bytes_before_counts']==33776
    # Rate exhaustion is lazy; a full block does not permute until used.
    # The one-lane mirror change on the same workload.
    assert workload_chunks()==9
    mirror=inventory_counts(inventory(mirror=True))
    assert mirror==(386,dict(commit=2,spartan=32,router=43,memory=80,reduce=56,open=173),193,33176)
    # Batching immediately follows the ChunkMirror coefficients.
    assert [inventory_counts(inventory(mirror=True,chunks=n))[1]['reduce']
            for n in (12,13,14)]==[56,56,57]
    counted=looped_inventory_summary(mirror=True)
    assert (counted['front_end_round_count_words'],counted['whir_round_count_words'],
            counted['round_count_words'],counted['round_count_absorbed_bytes'],
            counted['absorbed_bytes_before_counts'])==(0,0,0,0,33176)
    # Native batches and proof size at (22,20,20), m = 2, one static sheet (protocol Performance).
    assert native_batches(22,20,20)==(
        ('spartan.outer',28,3),('router.slots',17,2),('router.cycles',22,5),('memory.read',42,3),
        ('memory.value',22,4),('memory.bytecode',20,2),('reduce.cycles',22,6))
    sizes={k:(v['rounds'],v['handoff'],v['columns'],v['elements'],v['bytes'])
           for k,v in reference_report().items()}
    assert sizes==({
        ('rv64i_zicclsm','committed',True):(618,39,768,1425,22800),
        ('rv64i_zicclsm','committed',False):(644,44,768,1456,23296),
        ('rv64i_zicclsm','public',True):(614,38,256,908,14528),
        ('rv64i_zicclsm','public',False):(640,43,256,939,15024),
        ('rv64i','committed',True):(618,39,768,1425,22800),
        ('rv64i','committed',False):(644,44,768,1456,23296),
        ('rv64i','public',True):(614,38,256,908,14528),
        ('rv64i','public',False):(640,43,256,939,15024)})
    setup=Sponge(); setup.absorb(32+8+32+8*8+32); assert setup.calls==1
    sp=Sponge(); sp.absorb(RATE); assert sp.calls==0
    before=(sp.a,sp.s,sp.calls,sp.bytes)
    sp.squeeze(0); assert (sp.a,sp.s,sp.calls,sp.bytes)==before
    sp.absorb(8); assert sp.calls==1
    sp.squeeze(RATE); assert sp.calls==2
    sp.squeeze(8); assert sp.calls==3
    fragments = {kind: inventory_counts(phase_entries(kind, 8 if kind == 'static-columns' else 9), False)[0]
                 for kind in ('trace-columns', 'static-columns',
                              'static-bridge', 'joined-bridge')}
    assert fragments == {'trace-columns': 2, 'static-columns': 2,
                         'static-bridge': 1, 'joined-bridge': 1}
    # The first sheet draw and rho share a rate block when space remains.
    assert inventory_counts(phase_entries('trace-columns', 10), False)[0] == 2
    assert inventory_counts(phase_entries('trace-columns', 16), False)[0] == 2
    assert inventory_counts(phase_entries('trace-columns', 17), False)[0] == 3
    print('phase-entry fragments:', fragments)
    print('PASS: inventory matches all legacy events; SHA-256',TRACE_SHA256)
    print('legacy: 942 transcript + 206 predicate = 1148')
    print('round counts: zero absorbed count words; 33,776 absorbed bytes; zero direct wire count bytes')
    print('positional:',result,'; supplied replay: 440')
    print('mirror (N_ch = 9):',mirror,'; zero count words; 33,176 absorbed bytes')
    print('mirror proof (22,20,20), rv64i_zicclsm committed: 618 + 39 + 768 = 1,425 elements, 22,800 bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.check: check()
    else: print(inventory_counts())
