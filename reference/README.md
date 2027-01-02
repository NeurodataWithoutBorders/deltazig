# Reference decoder

`deltazig_reference.py` is the reference decoder of `SPEC.md` section 10, with an encoder that writes the test files. It follows the specification step by step, so that it can be checked against the specification by reading it, and it is not meant to be fast. It needs Python 3.10 or later, NumPy, and the zstandard and xxhash packages.

```python
import deltazig_reference

array = deltazig_reference.decode(chunk)  # raises DecodeError, whose .condition is the number of the condition of section 7
chunk = deltazig_reference.encode(array)  # B, the mode, the split and the plane coding of section 8, without a value map or a predictor
```

- `generate_conformance.py` writes the test files in `conformance/`.
- `test_reference.py` checks the reference decoder against the test files, and its transform against a second statement of section 5 that computes one value at a time. Run it with `python -m pytest reference`.
