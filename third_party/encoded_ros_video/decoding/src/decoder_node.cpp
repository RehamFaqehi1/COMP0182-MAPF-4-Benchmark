#include "ros_video_decoder/decoder.hpp"

#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>
#include <utility>

namespace ros_video_decoder {
class DecoderNode final : public rclcpp::Node {
  public:
    DecoderNode()
        : Node("ros_video_decoder"), m_decoder([this](Decoder::Frame frame) {
              if (m_raw) {
                  m_raw->publish(*frame);
              }

              if (m_worker) {
                  m_worker->submit(std::move(frame));
              }
          }) {
        rcl_interfaces::msg::ParameterDescriptor startup;
        startup.read_only = true;
        const auto config = declare_parameter<std::string>("task_config", "", startup);
        if (declare_parameter("publish_raw", true, startup)) {
            m_raw = create_publisher<Image>("camera/video_raw", 1);
        }

        if (declare_parameter("publish_annotated", false, startup)) {
            m_annotated =
                create_publisher<Image>("camera/video_annotated", rclcpp::QoS(1).best_effort());
        }

        if (declare_parameter("publish_observations", false, startup)) {
            m_observations = create_publisher<std_msgs::msg::String>("vision/observations", 1);
        }

        // raw output alone can skip marker detection
        if (m_annotated || m_observations) {
            m_worker = ArucoWorker::create(
                config, get_parameter("use_sim_time").as_bool(),
                {bool(m_annotated), bool(m_observations)}, get_clock(),
                [this](VisionResult result) {
                    if (result.m_image) {
                        m_annotated->publish(*result.m_image);
                    }

                    if (result.m_observations) {
                        std_msgs::msg::String message;
                        message.data = std::move(*result.m_observations);
                        m_observations->publish(message);
                    }
                },
                [this](const std::string& error) { RCLCPP_ERROR(get_logger(), "%s", error.c_str()); });
        }

        if (m_raw || m_worker) {
            m_subscription = create_subscription<Packet>(
                "camera/video_encoded", rclcpp::QoS(5).best_effort(),
                [this](Packet::ConstSharedPtr packet) {
                    try {
                        m_decoder.decode(*packet);
                    } catch (const std::exception& error) {
                        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
                    }
                });
        }
    }

  private:
    using Packet = ffmpeg_image_transport_msgs::msg::FFMPEGPacket;

    Decoder m_decoder;

    rclcpp::Publisher<Image>::SharedPtr m_raw, m_annotated;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr m_observations;

    std::unique_ptr<ArucoWorker> m_worker;
    rclcpp::Subscription<Packet>::SharedPtr m_subscription;
};
} // namespace ros_video_decoder

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    int status = 0;
    try {
        rclcpp::spin(std::make_shared<ros_video_decoder::DecoderNode>());
    } catch (const std::exception& error) {
        RCLCPP_ERROR(rclcpp::get_logger("ros_video_decoder"), "%s", error.what());
        status = 1;
    }

    rclcpp::shutdown();
    return status;
}
