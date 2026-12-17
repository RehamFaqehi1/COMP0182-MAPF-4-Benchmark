#pragma once

#include <cstdint>
#include <string>

namespace ros_video_encoder {
struct CameraSettings {
    std::int64_t m_width = 1080, m_height = 720;
    std::int64_t m_fps = 24;

    std::int64_t m_bitrateBps = 5000000;
    std::string m_codec = "h264";
};
} // namespace ros_video_encoder
