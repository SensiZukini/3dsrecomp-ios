// Included inside the Metal backend. Match both legacy Citra rows and raw PICA data.
extern "C" u64 hd_hash(const u8 *, size_t);

struct HdCacheEntry {
    id<MTLTexture> tex;
    u32 ul = 0;
    size_t bytes = 0;
    u64 last_use = 0;
};
static std::unordered_map<const std::string *, HdCacheEntry> hd_cache;
static size_t hd_bytes = 0;

static u64 hd_group_key(u32 w, u32 h, u32 fmt) { return ((u64)w << 32) | ((u64)h << 8) | fmt; }

static bool hd_is_png_base(const std::string &fn) {
    if (fn.size() < 5 || fn[0] == '.') return false;
    auto tolower_str = [](std::string s) {
        for (char &c : s) c = (char)tolower((unsigned char)c);
        return s;
    };
    const std::string low = tolower_str(fn);
    if (low.compare(low.size() - 4, 4, ".png") != 0) return false;
    // Skip Citra secondary mipmap files (_mip1, _mip2, ...); allow base or _mip0.
    const size_t mip = low.rfind("_mip");
    if (mip != std::string::npos) {
        const size_t digits = mip + 4;
        const size_t end = low.size() - 4;
        if (digits < end && std::all_of(low.begin() + digits, low.begin() + end, ::isdigit))
            return low.compare(digits, end - digits, "0") == 0;
    }
    return true;
}

static void hd_scan_dir(const std::string &root, std::unordered_map<u64, std::unordered_map<u64, std::string>> &out,
                        size_t &count) {
    std::error_code ec;
    const std::filesystem::path base(root);
    if (!std::filesystem::is_directory(base, ec)) return;
    std::vector<std::filesystem::path> files;
    for (auto it = std::filesystem::recursive_directory_iterator(
             base, std::filesystem::directory_options::follow_directory_symlink, ec);
         it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) {
            ec.clear();
            continue;
        }
        const std::string fn = it->path().filename().string();
        if (fn.empty() || fn[0] == '.') {
            if (it->is_directory(ec)) it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(ec) && hd_is_png_base(fn)) files.push_back(it->path());
    }
    // Sort lexicographically by relative path so numbered folders (01_..05_, Optional) apply in predictable order.
    std::sort(files.begin(), files.end());
    for (const auto &p : files) {
        const std::string fn = p.filename().string();
        unsigned w, h, f;
        unsigned long long hash;
        if (sscanf(fn.c_str(), "tex1_%ux%u_%16llx_%u", &w, &h, &hash, &f) != 4) continue;
        auto &group = out[hd_group_key(w, h, f)];
        if (group.emplace(hash, p.string()).second) count++;
        else group[hash] = p.string();
    }
}

static void hd_refresh_uses() {
    std::unordered_map<const void *, u64> tex_use;
    tex_use.reserve(tex_cache.size());
    for (const auto &kv : tex_cache) {
        if (!kv.second.tex) continue;
        const void *ptr = (__bridge const void *)kv.second.tex;
        auto it = tex_use.find(ptr);
        if (it == tex_use.end()) tex_use.emplace(ptr, kv.second.last_use);
        else it->second = std::max(it->second, kv.second.last_use);
    }
    for (auto &hk : hd_cache) {
        auto it = tex_use.find((__bridge const void *)hk.second.tex);
        if (it != tex_use.end()) hk.second.last_use = std::max(hk.second.last_use, it->second);
    }
}

static void hd_drop_entry(std::unordered_map<const std::string *, HdCacheEntry>::iterator hit) {
    id<MTLTexture> victim = hit->second.tex;
    hd_bytes -= hit->second.bytes;
    hd_cache.erase(hit);
    for (auto it = tex_cache.begin(); it != tex_cache.end();) {
        if (it->second.tex == victim && it->second.last_use < flush_no) it = tex_cache.erase(it);
        else ++it;
    }
}

// Periodically release HD textures untouched for ~1800 flushes (~6-15s) so old menus/chapters don't pin RAM.
static void hd_sweep_idle() {
    static constexpr u64 kIdleFlushes = 1800;
    static u64 last_sweep = 0;
    if (hd_cache.empty() || flush_no - last_sweep < 180) return;
    last_sweep = flush_no;
    hd_refresh_uses();
    for (auto it = hd_cache.begin(); it != hd_cache.end();) {
        if (it->second.last_use + kIdleFlushes < flush_no) {
            auto cur = it++;
            hd_drop_entry(cur);
        } else {
            ++it;
        }
    }
}

static void hd_evict_budget(size_t needed) {
    if (tf_bytes + hd_bytes + needed <= kTfBudget) return;
    hd_refresh_uses();
    while (tf_bytes + hd_bytes + needed > kTfBudget) {
        u64 best_use = flush_no;
        bool best_is_hd = false;
        const std::string *best_hd = nullptr;
        u64 best_tex = 0;
        for (const auto &hk : hd_cache) {
            if (hk.second.last_use < best_use) {
                best_use = hk.second.last_use;
                best_hd = hk.first;
                best_is_hd = true;
            }
        }
        for (const auto &kv : tex_cache) {
            if (kv.second.bytes && kv.second.last_use < best_use) {
                best_use = kv.second.last_use;
                best_tex = kv.first;
                best_is_hd = false;
            }
        }
        if (best_use >= flush_no) break;
        if (best_is_hd) {
            auto hit = hd_cache.find(best_hd);
            if (hit == hd_cache.end()) break;
            hd_drop_entry(hit);
        } else {
            auto tit = tex_cache.find(best_tex);
            if (tit == tex_cache.end()) break;
            tf_bytes -= tit->second.bytes;
            tex_cache.erase(tit);
        }
    }
}

static const std::string *hd_find_path(const TexEntry &e) {
    using Group = std::unordered_map<u64, std::string>;
    static const auto index = [] {
        std::unordered_map<u64, Group> result;
        size_t count = 0;
        if (NSString *res = NSBundle.mainBundle.resourcePath)
            hd_scan_dir([res stringByAppendingPathComponent:@"textures"].fileSystemRepresentation, result, count);
        if (!g_save_base.empty()) {
            char tid[32];
            snprintf(tid, sizeof tid, "%016llx", (unsigned long long)g_game.program_id);
            hd_scan_dir(g_save_base + "/" + tid + "/textures", result, count);
        }
        if (const char *env = getenv("RECOMP_HD_TEXTURES"); env && env[0]) hd_scan_dir(env, result, count);
        LOG("AAHD: indexed %zu PNGs\n", count);
        return result;
    }();
    auto group = index.find(hd_group_key(e.w, e.h, e.fmt));
    if (group == index.end()) return nullptr;
    const auto &files = group->second;
    const u8 *raw = pptr(e.addr);
    if (!raw) return nullptr;
    auto file = files.find(hd_hash(raw, texture_level_bytes(e.w, e.h, e.fmt)));
    if (file == files.end()) {
        if (e.fmt <= 4) {
            const unsigned b = e.fmt == 0 ? 4 : e.fmt == 1 ? 3 : 2;
            std::vector<u8> rows((size_t)e.w * e.h * b);
            for (unsigned y = 0; y < e.h; y++)
                for (unsigned x = 0; x < e.w; x++)
                    memcpy(rows.data() + ((e.h - 1 - y) * e.w + x) * b, raw + tiled_offset(x, y, e.w, b), b);
            file = files.find(hd_hash(rows.data(), rows.size()));
        } else if (e.lv[0].data.size() >= (size_t)e.w * e.h) {
            file = files.find(hd_hash((const u8 *)e.lv[0].data.data(), (size_t)e.w * e.h * 4));
        }
    }
    return file == files.end() ? nullptr : &file->second;
}

static id<MTLTexture> hd_texture(const TexEntry &e, u32 *out_ul = nullptr) {
    const std::string *path = hd_find_path(e);
    if (!path) return nil;
    if (auto it = hd_cache.find(path); it != hd_cache.end()) {
        it->second.last_use = flush_no;
        if (out_ul) *out_ul = it->second.ul;
        return it->second.tex;
    }
    png_image im{};
    im.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&im, path->c_str())) return nil;
    im.format = PNG_FORMAT_RGBA;
    const unsigned w = im.width, h = im.height;
    if (!w || !h || w > 8192 || h > 8192 || (u64)w * e.h != (u64)h * e.w) {
        png_image_free(&im);
        return nil;
    }
    const u32 ratio = (e.w && w >= e.w && w % e.w == 0) ? w / e.w : 1;
    const u32 ul = (ratio >= 2 && (ratio & (ratio - 1)) == 0) ? (u32)__builtin_ctz(ratio) : 0;
    u32 max_mips = 1;
    for (u32 tw = w, th = h; tw > 1 || th > 1; tw = std::max(1u, tw >> 1), th = std::max(1u, th >> 1)) max_mips++;
    const u32 mips = ul ? std::min<u32>(max_mips, (u32)e.levels + ul) : 1;
    const size_t base_bytes = (size_t)w * h * 4;
    const size_t cost = base_bytes + (mips > 1 ? base_bytes / 3 : 0);
    hd_evict_budget(cost);
    if (tf_bytes + hd_bytes + cost > kTfBudget + (64u << 20)) {
        png_image_free(&im);
        return nil;
    }
    std::vector<u8> pixels(PNG_IMAGE_SIZE(im));
    const int ok = png_image_finish_read(&im, nullptr, pixels.data(), -int(w * 4), nullptr);
    png_image_free(&im);
    if (!ok) return nil;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:w height:h mipmapped:(mips > 1)];
    if (mips > 1) d.mipmapLevelCount = mips;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
    if (!tex) return nil;
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:w * 4];
    if (mips > 1) {
        tf_cb_begin();
        id<MTLBlitCommandEncoder> be = [tf_cb blitCommandEncoder];
        label(be, "aahd mipmaps %ux%u", w, h);
        [be generateMipmapsForTexture:tex];
        [be endEncoding];
    }
    hd_cache[path] = {tex, ul, cost, flush_no};
    hd_bytes += cost;
    if (out_ul) *out_ul = ul;
    LOG("AAHD: loaded %s (%ux%u, mips=%u)\n", path->c_str(), w, h, mips);
    return tex;
}
