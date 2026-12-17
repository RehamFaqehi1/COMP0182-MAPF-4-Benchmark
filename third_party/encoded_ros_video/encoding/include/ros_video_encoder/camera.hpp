#pragma once

#include "ros_video_encoder/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ros_video_encoder {
// repeat SPS/PPS at keyframes; allow late joins
inline constexpr char packet_sink[] =
    "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au"
    " ! appsink name=packets sync=false max-buffers=5";

std::string capturePipeline(const CameraSettings& settings);
std::string opticalFrame(const std::string& node_namespace);
bool isH264Keyframe(const std::vector<std::uint8_t>& data);
} // namespace ros_video_encoder
