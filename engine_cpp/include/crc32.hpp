#pragma once
#include <cstdint>
#include <cstddef>

// Standard CRC-32 (IEEE 802.3 polynomial, 0xEDB88320) — required by the ZIP
// format (used to build .npz files readable by numpy) regardless of the
// compression method.
uint32_t crc32_compute(const uint8_t* data, size_t len);
