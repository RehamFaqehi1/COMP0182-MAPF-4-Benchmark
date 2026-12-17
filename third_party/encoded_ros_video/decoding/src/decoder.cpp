#include "ros_video_decoder/decoder.hpp"
#include <ffmpeg_encoder_decoder/decoder.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ros_video_decoder {
namespace {
// the encoder sends Annex B access units with SPS/PPS before each IDR
std::string_view sequenceParameterSet(std::string_view bytes) {
    constexpr std::string_view prefix("\0\0\1", 3);
    auto start = bytes.find(prefix);
    while (start != bytes.npos) {
        bytes.remove_prefix(start + prefix.size());
        const auto next = bytes.find(prefix);
        if (!bytes.empty() && (bytes.front() & 0x1f) == 7) {
            auto sps = bytes.substr(0, next);
            // a four-byte start code or trailing zero bytes belong to the byte stream
            return sps.substr(0, sps.find_last_not_of('\0') + 1);
        }

        start = next;
    }

    return {};
}
} // namespace

Decoder::Decoder(std::function<void(Frame)> on_frame) : m_onFrame(std::move(on_frame)) {
    if (!m_onFrame) {
        throw std::invalid_argument("A frame callback is required");
    }
}

Decoder::~Decoder() = default;

void Decoder::decode(const ffmpeg_image_transport_msgs::msg::FFMPEGPacket& packet) {
    // select by codec name; pass the full descriptor to FFmpeg
    const auto codec = packet.encoding.substr(0, packet.encoding.find(';'));
    if (codec != "h264") {
        reset();
        throw std::invalid_argument("Unsupported video codec '" + codec + "'. Supported codec: h264");
    }

    if (packet.data.empty()) {
        return;
    }

    try {
        const bool keyframe = (packet.flags & AV_PKT_FLAG_KEY) != 0;
        if (keyframe) {
            const auto sps = sequenceParameterSet({
                reinterpret_cast<const char*>(packet.data.data()), packet.data.size()});
            if (!sps.empty() && sps != m_sequenceParameters) {
                // the backend caches its colour converter at the first frame's dimensions
                reset();
                m_sequenceParameters.assign(sps);
            }
        }

        if (!m_decoder) {
            // predicted frames need a reference from this stream
            if (!keyframe) {
                return;
            }

            m_decoder = std::make_unique<ffmpeg_encoder_decoder::Decoder>();
            m_decoder->setOutputMessageEncoding("bgr8");
            if (!m_decoder->initialize(
                    packet.encoding, [this](const Frame& frame, auto&&...) { m_onFrame(frame); },
                    codec)) {
                throw std::runtime_error("Could not initialise the " + codec + " decoder");
            }
        }

        if (!m_decoder->decodePacket(packet.encoding, packet.data.data(), packet.data.size(),
                                     packet.pts, packet.header.frame_id, packet.header.stamp)) {
            throw std::runtime_error("Decode failed. Waiting for the next keyframe");
        }
    } catch (...) {
        reset();
        throw;
    }
}

void Decoder::reset() {
    m_decoder.reset();
    m_sequenceParameters.clear();
}
} // namespace ros_video_decoder
