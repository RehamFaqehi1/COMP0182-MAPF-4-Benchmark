#include "ros_video_decoder/decoder.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace {
using ros_video_decoder::Decoder;
using Packet = ffmpeg_image_transport_msgs::msg::FFMPEGPacket;

// two Annex B access units from a 32x32 black x264 baseline stream, AUDs included
const std::vector<uint8_t> keyframe{
    0,    0,    0, 1,    9,    0x10, 0,    0,    0,    1,    0x67, 0x42, 0xc0, 0x0a, 0xd9,
    0x09, 0x6c, 4, 0x40, 0,    0,    3,    0,    0x40, 0,    0,    3,    0,    0xa3, 0xc4,
    0x89, 0x92, 0, 0,    0,    1,    0x68, 0xcb, 0x83, 0xcb, 0x20, 0,    0,    1,    0x65,
    0x88, 0x84, 4, 0xbc, 0x98, 0xa0, 0,    0x38, 0xa3, 0x27, 0x5d, 0x78};
const std::vector<uint8_t> predicted{0, 0, 0, 1, 9, 0x30, 0, 0, 1, 0x41, 0x9a, 0x38, 0x0b, 0xf9, 0x60};

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

class DecoderNodeTest : public ::testing::Test {
  protected:
    void SetUp() override {
        child = fork();
        ASSERT_NE(child, -1) << "fork failed, errno " << errno;
        if (child == 0) {
            execl(DECODER_NODE_PATH, DECODER_NODE_PATH, "--ros-args", "-r",
                  "__ns:=/decoder_smoke", static_cast<char*>(nullptr));
            _exit(127);
        }
        rclcpp::init(0, nullptr);
    }

    void TearDown() override {
        if (child > 0) {
            // Give ROS a chance to shut down before enforcing the test deadline.
            kill(child, SIGTERM);
            const auto deadline = Clock::now() + 2s;
            int status = 0;
            pid_t waited;
            do {
                waited = waitpid(child, &status, WNOHANG);
                if (waited == child || (waited < 0 && errno != EINTR)) {
                    break;
                }
                std::this_thread::sleep_for(20ms);
            } while (Clock::now() < deadline);
            if (waited == 0 || (waited < 0 && errno == EINTR)) {
                kill(child, SIGKILL);
                do {
                    waited = waitpid(child, &status, 0);
                } while (waited < 0 && errno == EINTR);
            }
            EXPECT_EQ(waited, child);
            if (waited == child && WIFEXITED(status)) {
                EXPECT_EQ(WEXITSTATUS(status), 0);
            }
        }
        if (rclcpp::ok()) {
            rclcpp::shutdown();
        }
    }

  private:
    pid_t child = -1;
};

TEST_F(DecoderNodeTest, PublishesRawImageWithEncodedPacketHeader) {
    using ros_video_decoder::Image;
    auto node = std::make_shared<rclcpp::Node>("probe", "/decoder_smoke");
    auto encoded = node->create_publisher<Packet>("camera/video_encoded", rclcpp::QoS(1).best_effort());
    auto raw = node->create_subscription<Image>("camera/video_raw", 1, [](Image::ConstSharedPtr) {});

    const auto discovery_deadline = Clock::now() + 10s;
    while ((encoded->get_subscription_count() == 0 || raw->get_publisher_count() == 0)
           && Clock::now() < discovery_deadline) {
        std::this_thread::sleep_for(20ms);
    }
    ASSERT_GT(encoded->get_subscription_count(), 0u) << "Decoder did not subscribe to camera/video_encoded";
    ASSERT_GT(raw->get_publisher_count(), 0u) << "Decoder did not advertise camera/video_raw";

    Packet packet;
    packet.header.frame_id = "decoder_smoke/camera_optical_frame";
    packet.header.stamp.sec = 123;
    packet.header.stamp.nanosec = 456789;
    packet.width = packet.height = 32;
    packet.encoding = "h264;yuv420p;bgr8;bgr8";
    packet.flags = 1;
    packet.data = keyframe;

    Image image;
    const auto context = node->get_node_base_interface()->get_context();
    const auto delivery_deadline = Clock::now() + 5s;
    do {
        encoded->publish(packet);
        if (rclcpp::wait_for_message(image, raw, context, 100ms)) {
            EXPECT_EQ(image.width, 32u);
            EXPECT_EQ(image.height, 32u);
            EXPECT_EQ(image.encoding, "bgr8");
            EXPECT_EQ(image.header, packet.header);
            return;
        }
    } while (Clock::now() < delivery_deadline);
    FAIL() << "Timed out waiting for camera/video_raw";
}

TEST(Decoder, WaitsForKeyframeAndDeliversSourceHeaderAndBgrPixels) {
    std::vector<Decoder::Frame> frames;
    Decoder decoder([&](Decoder::Frame frame) { frames.push_back(std::move(frame)); });
    Packet packet;
    packet.header.frame_id = "tb1/camera_optical_frame";
    packet.encoding = "h264;yuv420p;bgr8;bgr8";
    packet.width = packet.height = 32;
    const auto send = [&](bool key) {
        ++packet.header.stamp.sec;
        ++packet.pts;
        packet.flags = key;
        packet.data = key ? keyframe : predicted;
        decoder.decode(packet);
    };
    send(false);
    EXPECT_TRUE(frames.empty());
    send(true);
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames.back()->header, packet.header);
    EXPECT_EQ(frames.back()->encoding, "bgr8");
    EXPECT_EQ(frames.back()->width, 32u);
    EXPECT_EQ(frames.back()->height, 32u);
    EXPECT_EQ(frames.back()->data.size(), frames.back()->step * 32u);
    send(false);
    ASSERT_EQ(frames.size(), 2u);
    EXPECT_EQ(frames.back()->header, packet.header);

    decoder.reset();
    send(false);
    EXPECT_EQ(frames.size(), 2u);
    send(true);
    ASSERT_EQ(frames.size(), 3u);
    EXPECT_EQ(frames.back()->header, packet.header);

    // changing the packet encoding mid-stream is rejected by the FFmpeg backend
    packet.encoding = "h264";
    EXPECT_THROW(send(false), std::runtime_error);
    packet.encoding = "h264;yuv420p;bgr8;bgr8";
    send(false);
    EXPECT_EQ(frames.size(), 3u);
    send(true);
    ASSERT_EQ(frames.size(), 4u);
    EXPECT_EQ(frames.back()->header, packet.header);
}

TEST(Decoder, RejectsUnsupportedCodecsAndIgnoresEmptyPackets) {
    Decoder decoder([](Decoder::Frame) { FAIL() << "Unexpected frame"; });
    Packet packet;
    packet.encoding = "hevc;yuv420p;bgr8;bgr8";
    try {
        decoder.decode(packet);
        FAIL() << "Unsupported codec accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("hevc"), std::string::npos);
    }

    packet.encoding = "h264";
    EXPECT_NO_THROW(decoder.decode(packet));
}

TEST(Decoder, DecodesBareCodecAndWaitsForKeyframeAfterUnsupportedStream) {
    Decoder::Frame frame;
    Decoder decoder([&](Decoder::Frame decoded) { frame = std::move(decoded); });
    Packet packet;
    packet.encoding = "h264";
    packet.flags = 1;
    packet.data = keyframe;
    decoder.decode(packet);
    ASSERT_TRUE(frame);
    EXPECT_EQ(frame->encoding, "bgr8");
    frame.reset();
    packet.encoding = "hevc";
    EXPECT_THROW(decoder.decode(packet), std::invalid_argument);
    packet.encoding = "h264";
    packet.flags = 0;
    packet.data = predicted;
    decoder.decode(packet);
    EXPECT_FALSE(frame);
    packet.flags = 1;
    packet.data = keyframe;
    decoder.decode(packet);
    EXPECT_TRUE(frame);
}

TEST(Decoder, FollowsResolutionAndCadenceChangesWithoutReset) {
    // fixture of 30 red x264 baseline frames with AUDs, generated at 1920x1080 and 30 fps
    std::ifstream file(TEST_MEDIA_DIR "/red_1080p30.h264", std::ios::binary);
    ASSERT_TRUE(file.is_open());
    const std::vector<uint8_t> video{std::istreambuf_iterator<char>(file), {}};
    const std::array<uint8_t, 5> aud{0, 0, 0, 1, 9};
    ASSERT_GE(video.size(), aud.size());
    ASSERT_TRUE(std::equal(aud.begin(), aud.end(), video.begin()));

    Decoder::Frame frame;
    Decoder decoder([&](Decoder::Frame decoded) { frame = std::move(decoded); });
    Packet packet;
    packet.header.frame_id = "test/camera";
    packet.header.stamp.sec = 1;
    packet.encoding = "h264;yuv420p;bgr8;bgr8";
    // leave the optional size hints zero. The pixels and geometry come from the access unit
    packet.flags = 1;
    packet.data = keyframe;
    decoder.decode(packet);
    ASSERT_TRUE(frame);
    EXPECT_EQ(frame->width, 32u);

    unsigned count = 0;
    for (auto it = video.begin(); it != video.end(); ++count) {
        const auto next = std::search(it + aud.size(), video.end(), aud.begin(), aud.end());
        packet.data.assign(it, next);
        packet.flags = count == 0;
        packet.pts = count;
        packet.header.stamp.sec = 2;
        packet.header.stamp.nanosec = count * 1000000000ULL / 30;
        frame.reset();
        decoder.decode(packet);
        ASSERT_TRUE(frame);
        ASSERT_EQ(frame->width, 1920u);
        ASSERT_EQ(frame->height, 1080u);
        EXPECT_EQ(frame->header, packet.header);
        EXPECT_EQ(frame->encoding, "bgr8");
        const auto last_pixel = (frame->height - 1) * frame->step + (frame->width - 1) * 3;
        ASSERT_LT(last_pixel + 2, frame->data.size());
        // bottom-right pixel is red
        EXPECT_GT(frame->data[last_pixel + 2], 240);
        it = next;
    }

    EXPECT_EQ(count, 30u);

    packet.data = keyframe;
    packet.flags = 1;
    packet.pts = 0;
    packet.header.stamp.sec = 3;
    packet.header.stamp.nanosec = 0;
    frame.reset();
    decoder.decode(packet);
    ASSERT_TRUE(frame);
    EXPECT_EQ(frame->width, 32u);
    EXPECT_EQ(frame->height, 32u);
    EXPECT_EQ(frame->header, packet.header);
}
} // namespace
