#pragma once

#include <optional>
#include <sensor_msgs/msg/image.hpp>
#include <string>

namespace ros_video_decoder {
using Image = sensor_msgs::msg::Image;

struct ArucoOutputs {
    bool m_annotated = true, m_observations = true;
};

struct VisionResult {
    Image::ConstSharedPtr m_image;
    std::optional<std::string> m_observations;
};
} // namespace ros_video_decoder
