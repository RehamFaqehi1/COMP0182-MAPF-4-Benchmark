#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ros_video_encoder {
// blocks; callback runs on the calling thread
void readPackets(const std::string& description, const std::function<bool()>& running,
                 const std::function<void(std::vector<std::uint8_t>)>& receive,
                 std::chrono::milliseconds timeout = std::chrono::seconds(5));
} // namespace ros_video_encoder
