#pragma once

#include "ros_video_decoder/types.hpp"

#include <ffmpeg_image_transport_msgs/msg/ffmpeg_packet.hpp>
#include <functional>
#include <memory>
#include <string>

namespace ffmpeg_encoder_decoder {
class Decoder;
}

namespace rclcpp {
class Clock;
}

namespace ros_video_decoder {
class Decoder {
  public:
    using Frame = Image::ConstSharedPtr;

    explicit Decoder(std::function<void(Frame)> on_frame);
    ~Decoder();

    // delivers frames during decode(). After reset or failure, wait for a keyframe
    void decode(const ffmpeg_image_transport_msgs::msg::FFMPEGPacket& packet);
    void reset();

  private:
    std::function<void(Frame)> m_onFrame;

    std::unique_ptr<ffmpeg_encoder_decoder::Decoder> m_decoder;
    std::string m_sequenceParameters;
};

class ArucoWorker {
  public:
    // An empty config path selects the default dictionary. Callbacks run on the worker thread.
    static std::unique_ptr<ArucoWorker> create(
        const std::string& configPath, bool useSimTime, ArucoOutputs outputs,
        std::shared_ptr<rclcpp::Clock> clock, std::function<void(VisionResult)> onResult,
        std::function<void(const std::string&)> onError);
    virtual ~ArucoWorker() = default; // joins the worker before returning

    // A newer submission replaces any frame still waiting for processing.
    virtual void submit(Image::ConstSharedPtr frame) = 0;
};
} // namespace ros_video_decoder
