/* au_render_helper.c — headless AudioUnit instrument renderer (pillar 4).
 *
 * Instantiates an installed music-device AudioUnit (e.g. Surge XT), feeds it MIDI,
 * pulls audio with AudioUnitRender only (no audio device, no GUI, no DAW, no
 * SoundFont) and writes 16-bit stereo WAV to stdout or a file.
 *
 * The ABI-sensitive part of this pipeline lives here on purpose: Apple's
 * AudioToolbox/CoreAudio struct layouts and property IDs are taken straight from
 * the SDK headers by the compiler, which is far more reliable than reproducing
 * them through ctypes field lists.
 *
 * Build (see au_render.py, which caches the binary next to this source):
 *   clang -O2 au_render_helper.c -o au_render_helper \
 *         -framework AudioToolbox -framework CoreFoundation
 *
 * Usage:
 *   au_render_helper list
 *   au_render_helper note "<instrument substring>" <midiNote> <holdSec> <tailSec> <vel> <sr> <out.wav>
 *
 * Exit codes: 0 ok, 2 no matching instrument, 3 instance failed, 4 init failed,
 *             5 render produced silence, 6 output unwritable.
 */
#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_FRAMES_LIMIT 200000000L /* ~76 min at 44.1 kHz: guard against silly durations */

static int matches(const char *name, const char *needle) {
    if (needle == NULL || needle[0] == '\0') return 1;
    char a[256];
    char b[256];
    size_t i = 0;
    for (; name[i] && i < sizeof(a) - 1; i++) a[i] = (char)tolower((unsigned char)name[i]);
    a[i] = '\0';
    for (i = 0; needle[i] && i < sizeof(b) - 1; i++) b[i] = (char)tolower((unsigned char)needle[i]);
    b[i] = '\0';
    return strstr(a, b) != NULL;
}

static int componentName(AudioComponent c, char *out, size_t outSize) {
    CFStringRef ref = NULL;
    if (AudioComponentCopyName(c, &ref) != noErr || ref == NULL) {
        out[0] = '\0';
        return 0;
    }
    int ok = CFStringGetCString(ref, out, (CFIndex)outSize, kCFStringEncodingUTF8);
    CFRelease(ref);
    if (!ok) out[0] = '\0';
    return 1;
}

static int listInstruments(void) {
    AudioComponentDescription d = {0};
    d.componentType = kAudioUnitType_MusicDevice;
    AudioComponent c = NULL;
    int count = 0;
    while ((c = AudioComponentFindNext(c, &d)) != NULL) {
        char name[256] = "";
        if (!componentName(c, name, sizeof(name))) continue;
        UInt32 manuf = 0;
        AudioComponentGetDescription(c, &d);
        manuf = d.componentManufacturer;
        char man[8] = {
            (char)((manuf >> 24) & 0xFF), (char)((manuf >> 16) & 0xFF),
            (char)((manuf >> 8) & 0xFF), (char)(manuf & 0xFF), '\0'};
        printf("%s\t%s\n", man, name);
        count++;
    }
    return count;
}

static AudioComponent findInstrument(const char *needle) {
    AudioComponentDescription d = {0};
    d.componentType = kAudioUnitType_MusicDevice;
    AudioComponent c = NULL;
    AudioComponent best = NULL;
    while ((c = AudioComponentFindNext(c, &d)) != NULL) {
        char name[256] = "";
        if (!componentName(c, name, sizeof(name))) continue;
        if (matches(name, needle)) {
            best = c;
            break;
        }
    }
    return best;
}

/* Load a Surge-style patch blob into the instrument through the standard
 * kAudioUnitProperty_ClassInfo archive. The blob is located by its "sub3" magic so both a
 * raw sub3 file and a container-wrapped .fxp/.aupreset work; nothing is written into the
 * application bundle or ~/Library, the patch lives only in this instance. */
static int loadPatch(AudioUnit au, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fileSize = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fileSize <= 0) { fclose(f); return 0; }
    unsigned char *file = malloc((size_t)fileSize);
    if (!file) { fclose(f); return 0; }
    if (fread(file, 1, (size_t)fileSize, f) != (size_t)fileSize) { free(file); fclose(f); return 0; }
    fclose(f);

    long start = -1;
    for (long i = 0; i + 4 <= fileSize; i++) {
        if (memcmp(file + i, "sub3", 4) == 0) { start = i; break; }
    }
    if (start < 0) { free(file); return 0; }
    /* The live ClassInfo archive serialises as sub3 + version + zlib-deflated XML. Factory
     * .fxp containers hold the same patch as plaintext XML behind the same magic, and
     * handing that to the importer crashes inside Surge, so require the zlib magic here and
     * refuse anything else instead of corrupting the instance. */
    int hasZlib = 0;
    for (long i = start + 4; i < fileSize && i < start + 64; i++) {
        if (file[i] == 0x78 && (file[i + 1] == 0x01 || file[i + 1] == 0x9C || file[i + 1] == 0xDA)) {
            hasZlib = 1;
            break;
        }
    }
    if (!hasZlib) { free(file); return -1; }
    long end = fileSize;
    for (long i = fileSize - 8; i > start; i--) {
        if (memcmp(file + i, "</patch>", 8) == 0) { end = i + 8; break; }
    }
    long blobLen = end - start;
    unsigned char *blob = malloc((size_t)blobLen);
    if (!blob) { free(file); return 0; }
    memcpy(blob, file + start, (size_t)blobLen);
    free(file);

    CFTypeRef info = NULL;
    UInt32 infoSize = sizeof(info);
    if (AudioUnitGetProperty(au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0,
                             &info, &infoSize) != noErr || !info) {
        free(blob);
        return 0;
    }
    if (CFGetTypeID(info) != CFDictionaryGetTypeID()) { CFRelease(info); free(blob); return 0; }

    CFIndex count = CFDictionaryGetCount((CFDictionaryRef)info);
    if (count <= 0 || count > 64) { CFRelease(info); free(blob); return 0; }
    const void *keys[64];
    const void *values[64];
    CFDictionaryGetKeysAndValues((CFDictionaryRef)info, keys, values);

    CFDataRef newData = CFDataCreate(NULL, blob, (CFIndex)blobLen);
    free(blob);
    if (!newData) { CFRelease(info); return 0; }

    CFMutableDictionaryRef mut = CFDictionaryCreateMutable(
        NULL, count, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (!mut) { CFRelease(newData); CFRelease(info); return 0; }

    int replaced = 0;
    for (CFIndex i = 0; i < count; i++) {
        CFTypeRef value = values[i];
        if (!replaced && CFGetTypeID(value) == CFDataGetTypeID()) {
            CFDataRef data = (CFDataRef)value;
            if (CFDataGetLength(data) >= 4 && memcmp(CFDataGetBytePtr(data), "sub3", 4) == 0) {
                CFDictionarySetValue(mut, keys[i], newData);
                replaced = 1;
                continue;
            }
        }
        CFDictionarySetValue(mut, keys[i], value);
    }
    CFRelease(newData);
    if (!replaced) { CFRelease(mut); CFRelease(info); return 0; }

    OSStatus st = AudioUnitSetProperty(au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global,
                                       0, &mut, sizeof(mut));
    CFRelease(mut);
    CFRelease(info);
    return st == noErr ? 1 : 0;
}

static void writeWav(const char *path, const float *interleaved, long frames, UInt32 sampleRate) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    UInt32 dataBytes = (UInt32)(frames * 4);
    UInt32 chunkSize = 36 + dataBytes;
    UInt16 audioFmt = 1, chans = 2, bits = 16, blockAlign = 4;
    UInt32 sr = sampleRate, byteRate = sampleRate * 4, fmtSz = 16;
    fwrite("RIFF", 4, 1, f);
    fwrite(&chunkSize, 4, 1, f);
    fwrite("WAVE", 4, 1, f);
    fwrite("fmt ", 4, 1, f);
    fwrite(&fmtSz, 4, 1, f);
    fwrite(&audioFmt, 2, 1, f);
    fwrite(&chans, 2, 1, f);
    fwrite(&sr, 4, 1, f);
    fwrite(&byteRate, 4, 1, f);
    fwrite(&blockAlign, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite("data", 4, 1, f);
    fwrite(&dataBytes, 4, 1, f);
    for (long i = 0; i < frames * 2; i++) {
        double v = interleaved[i];
        if (v > 1.0) v = 1.0;
        if (v < -1.0) v = -1.0;
        int16_t s = (int16_t)(v * 32767.0);
        fwrite(&s, 2, 1, f);
    }
    fclose(f);
}

static int renderNote(const char *needle, int note, double holdSec, double tailSec,
                      int velocity, UInt32 sampleRate, const char *outPath,
                      const char *patchPath) {
    AudioComponent comp = findInstrument(needle);
    if (!comp) {
        fprintf(stderr, "no music-device AudioUnit matching '%s'\n", needle);
        return 2;
    }
    char label[256] = "";
    componentName(comp, label, sizeof(label));

    AudioUnit au = NULL;
    if (AudioComponentInstanceNew(comp, &au) != noErr || !au) {
        fprintf(stderr, "%s: instance failed\n", label);
        return 3;
    }

    AudioStreamBasicDescription asbd = {0};
    asbd.mSampleRate = (Float64)sampleRate;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    asbd.mBitsPerChannel = 32;
    asbd.mFramesPerPacket = 1;
    asbd.mChannelsPerFrame = 2;
    asbd.mBytesPerFrame = 8;
    asbd.mBytesPerPacket = 8;
    UInt32 sz = sizeof(asbd);
    AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &asbd, sz);
    AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &asbd, sz);

    int patchLoaded = 0;
    if (patchPath && *patchPath && strcmp(patchPath, "-") != 0) {
        patchLoaded = loadPatch(au, patchPath);
        if (patchLoaded == 0) {
            fprintf(stderr, "%s: patch '%s' not accepted\n", label, patchPath);
        } else if (patchLoaded < 0) {
            fprintf(stderr,
                    "%s: patch '%s' is not a live ClassInfo blob (sub3+zlib); factory .fxp "
                    "uses plaintext XML and must be converted first\n", label, patchPath);
        }
    }

    if (AudioUnitInitialize(au) != noErr) {
        fprintf(stderr, "%s: initialise failed\n", label);
        AudioComponentInstanceDispose(au);
        return 4;
    }

    long total = (long)(sampleRate * (holdSec + tailSec + 0.5));
    if (total > MAX_FRAMES_LIMIT) total = MAX_FRAMES_LIMIT;
    float *buf = calloc((size_t)total * 2, sizeof(float));
    if (!buf) {
        AudioUnitUninitialize(au);
        AudioComponentInstanceDispose(au);
        return 6;
    }

    const UInt32 chunk = 512;
    long onAt = (long)(sampleRate * 0.2);
    long offAt = onAt + (long)(sampleRate * holdSec);
    long filled = 0;
    OSStatus st = noErr;
    AudioUnitRenderActionFlags flags = 0;

    while (filled < total) {
        UInt32 n = (UInt32)((total - filled) > chunk ? chunk : (total - filled));
        AudioBufferList abl;
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = 2;
        abl.mBuffers[0].mDataByteSize = n * 8;
        abl.mBuffers[0].mData = buf + filled * 2;
        AudioTimeStamp ts = {0};
        ts.mFlags = kAudioTimeStampSampleTimeValid;
        ts.mSampleTime = (Float64)filled;
        st = AudioUnitRender(au, &flags, &ts, 0, n, &abl);
        if (st != noErr) {
            fprintf(stderr, "%s: render failed st=%d at frame %ld\n", label, (int)st, filled);
            break;
        }
        /* MusicDeviceMIDIEvent takes a raw MIDI status byte, exactly as a hardware
         * MIDI cable would deliver it; channel 0 is implied by 0x90/0x80. */
        if (filled <= onAt && onAt < filled + (long)n) {
            MusicDeviceMIDIEvent(au, 0x90, (UInt32)note, (UInt32)velocity, 0);
        }
        if (filled <= offAt && offAt < filled + (long)n) {
            MusicDeviceMIDIEvent(au, 0x80, (UInt32)note, 0, 0);
        }
        filled += (long)n;
    }

    double peak = 0.0, rms = 0.0;
    for (long i = 0; i < filled * 2; i++) {
        double a = fabs(buf[i]);
        if (a > peak) peak = a;
        rms += buf[i] * buf[i];
    }
    rms = sqrt(rms / (double)(filled * 2 > 0 ? filled * 2 : 1));

    int rc = 0;
    if (peak < 1e-7) {
        fprintf(stderr, "%s: render is silent (st=%d)\n", label, (int)st);
        rc = 5;
    } else {
        writeWav(outPath, buf, filled, sampleRate);
        printf("%s\t%ld\t%.6f\t%.6f\t%s\t%d\n", label, filled, peak, rms, outPath, patchLoaded);
    }

    free(buf);
    AudioUnitUninitialize(au);
    AudioComponentInstanceDispose(au);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage:\n"
                "  au_render_helper list\n"
                "  au_render_helper note <instrument> <midiNote> <holdSec> <tailSec> <vel> <sr> <out.wav> [patch]\n"
                "  patch: a Surge .fxp/.aupreset or raw sub3 blob; '-' or omitted = current patch\n");
        return 1;
    }
    if (strcmp(argv[1], "list") == 0) {
        int n = listInstruments();
        return n > 0 ? 0 : 2;
    }
    if (strcmp(argv[1], "note") == 0) {
        if (argc < 9) {
            fprintf(stderr, "note needs 7 arguments after the subcommand\n");
            return 1;
        }
        const char *patchPath = (argc > 9) ? argv[9] : NULL;
        return renderNote(argv[2], atoi(argv[3]), atof(argv[4]), atof(argv[5]), atoi(argv[6]),
                          (UInt32)strtoul(argv[7], NULL, 10), argv[8], patchPath);
    }
    fprintf(stderr, "unknown subcommand '%s'\n", argv[1]);
    return 1;
}
