#include "zip_writer.hpp"
#include "crc32.hpp"

namespace zipwriter {

namespace {
void put_u16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}
void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}
}  // namespace

std::vector<uint8_t> build_zip(const std::vector<ZipEntry>& entries) {
    std::vector<uint8_t> out;
    std::vector<uint32_t> local_offsets(entries.size());
    std::vector<uint32_t> crcs(entries.size());

    // FIXED INEFFICIENCY: without reserve(), the out vector grows via
    // repeated push_back/insert (unlike npy_format.cpp, which already did
    // reserve correctly), causing reallocate-and-copy of the entire
    // already-accumulated buffer — measurable on .npz files hundreds of MB
    // in size (PD is 64*64 floats per sample). Exact total size, same
    // arithmetic as the fields actually written below: 30 fixed bytes +
    // name + data for each local file header, 46 fixed bytes + name for
    // each central directory entry, 22 fixed bytes for the
    // end-of-central-directory.
    size_t total = 22;  // EOCD
    for (const auto& e : entries) total += 30 + e.name.size() + e.data.size() + 46 + e.name.size();
    out.reserve(total);

    for (size_t i = 0; i < entries.size(); i++) {
        const auto& e = entries[i];
        local_offsets[i] = static_cast<uint32_t>(out.size());
        uint32_t crc = crc32_compute(e.data.data(), e.data.size());
        crcs[i] = crc;

        put_u32(out, 0x04034b50u);  // local file header signature
        put_u16(out, 20);           // version needed to extract
        put_u16(out, 0);            // general purpose bit flag
        put_u16(out, 0);            // compression method: 0 = STORED
        put_u16(out, 0);            // last-modified time (arbitrary)
        put_u16(out, 0x21);         // last-modified date (1980-01-01, minimum valid value)
        put_u32(out, crc);
        put_u32(out, static_cast<uint32_t>(e.data.size()));  // compressed size == uncompressed (STORED)
        put_u32(out, static_cast<uint32_t>(e.data.size()));
        put_u16(out, static_cast<uint16_t>(e.name.size()));
        put_u16(out, 0);  // extra field length
        out.insert(out.end(), e.name.begin(), e.name.end());
        out.insert(out.end(), e.data.begin(), e.data.end());
    }

    uint32_t central_dir_offset = static_cast<uint32_t>(out.size());

    for (size_t i = 0; i < entries.size(); i++) {
        const auto& e = entries[i];
        put_u32(out, 0x02014b50u);  // central directory file header signature
        put_u16(out, 20);           // version made by
        put_u16(out, 20);           // version needed to extract
        put_u16(out, 0);            // flags
        put_u16(out, 0);            // method: STORED
        put_u16(out, 0);            // time
        put_u16(out, 0x21);         // date
        put_u32(out, crcs[i]);
        put_u32(out, static_cast<uint32_t>(e.data.size()));
        put_u32(out, static_cast<uint32_t>(e.data.size()));
        put_u16(out, static_cast<uint16_t>(e.name.size()));
        put_u16(out, 0);  // extra field length
        put_u16(out, 0);  // comment length
        put_u16(out, 0);  // disk number start
        put_u16(out, 0);  // internal file attributes
        put_u32(out, 0);  // external file attributes
        put_u32(out, local_offsets[i]);
        out.insert(out.end(), e.name.begin(), e.name.end());
    }

    uint32_t central_dir_size = static_cast<uint32_t>(out.size()) - central_dir_offset;

    put_u32(out, 0x06054b50u);  // end of central directory signature
    put_u16(out, 0);            // number of this disk
    put_u16(out, 0);            // disk where central directory starts
    put_u16(out, static_cast<uint16_t>(entries.size()));  // entries on this disk
    put_u16(out, static_cast<uint16_t>(entries.size()));  // total entries
    put_u32(out, central_dir_size);
    put_u32(out, central_dir_offset);
    put_u16(out, 0);  // comment length

    return out;
}

}  // namespace zipwriter
