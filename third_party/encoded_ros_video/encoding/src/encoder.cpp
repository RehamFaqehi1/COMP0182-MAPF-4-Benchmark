#include "ros_video_encoder/camera.hpp"
#include "ros_video_encoder/capture.hpp"

#include <ffmpeg_image_transport_msgs/msg/ffmpeg_packet.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <utility>

int main(int argc, char** argv) {
    using namespace ros_video_encoder;
    using Packet = ffmpeg_image_transport_msgs::msg::FFMPEGPacket;
    rclcpp::init(argc, argv);
    int status = 0;
    try {
        auto node = std::make_shared<rclcpp::Node>("camera");
        rcl_interfaces::msg::ParameterDescriptor startup;
        startup.read_only = true;
        CameraSettings settings;
        settings.m_codec = node->declare_parameter("codec", settings.m_codec, startup);
        settings.m_width = node->declare_parameter("width", settings.m_width, startup);
        settings.m_height = node->declare_parameter("height", settings.m_height, startup);
        settings.m_fps = node->declare_parameter("fps", settings.m_fps, startup);
        settings.m_bitrateBps =
            node->declare_parameter("bitrate_bps", settings.m_bitrateBps, startup);
        const auto frame =
            node->declare_parameter("frame_id", opticalFrame(node->get_namespace()), startup);
        const auto pipeline = capturePipeline(settings);
        const auto encoding = settings.m_codec + ";yuv420p;bgr8;bgr8";
        auto publisher =
            node->create_publisher<Packet>("camera/video_encoded", rclcpp::QoS(5).best_effort());
        rclcpp::executors::SingleThreadedExecutor executor;
        executor.add_node(node);
        std::uint64_t sequence = 0;
        readPackets(
            pipeline, [] { return rclcpp::ok(); },
            [&](std::vector<std::uint8_t> data) {
                if (!rclcpp::ok()) {
                    return;
                }

                executor.spin_some();
                Packet packet;
                packet.header.stamp = node->now();
                packet.header.frame_id = frame;
                packet.width = settings.m_width;
                packet.height = settings.m_height;
                packet.encoding = encoding;
                // count PTS in frames; the header carries ROS time
                packet.pts = sequence++;
                packet.flags = isH264Keyframe(data) ? 1 : 0;
                packet.data = std::move(data);
                publisher->publish(packet);
            });
    } catch (const std::exception& error) {
        if (rclcpp::ok()) {
            RCLCPP_ERROR(rclcpp::get_logger("camera"), "%s", error.what());
            status = 1;
        }
    }

    rclcpp::shutdown();
    return status;
}
