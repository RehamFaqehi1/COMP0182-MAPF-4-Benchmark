#include "ros_video_encoder/camera.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

using namespace ros_video_encoder;

TEST(CameraLogic, BuildsDefaultH264Pipeline) {
    const auto defaults = capturePipeline({});
    CameraSettings settings;
    EXPECT_EQ(settings.m_codec, "h264");
    settings.m_codec = "h264";
    EXPECT_EQ(capturePipeline(settings), defaults);
    EXPECT_NE(defaults.find("width=1080,height=720,framerate=24/1"), std::string::npos);
    EXPECT_NE(defaults.find("video_bitrate=5000000,h264_i_frame_period=24"), std::string::npos);
    EXPECT_NE(defaults.find(packet_sink), std::string::npos);
    EXPECT_NE(defaults.find("level=(string)3.1 !"), std::string::npos);
}

TEST(CameraLogic, ReportsUnsupportedCodec) {
    CameraSettings settings;
    settings.m_codec = "hevc";
    try {
        capturePipeline(settings);
        FAIL() << "Unsupported codec accepted";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("hevc"), std::string::npos) << error.what();
    }
}

TEST(CameraLogic, SelectsLevelForResolutionFrameRateAndBitrate) {
    EXPECT_NE(capturePipeline({1280, 720, 30, 14000000}).find("level=(string)3.1 !"), std::string::npos);
    const auto full_hd = capturePipeline({1920, 1080, 30, 5000000});
    EXPECT_NE(full_hd.find("width=1920,height=1080,framerate=30/1"), std::string::npos);
    EXPECT_NE(full_hd.find("level=(string)4 !"), std::string::npos);
    EXPECT_NE(capturePipeline({1280, 720, 60, 5000000}).find("level=(string)4 !"), std::string::npos);
    EXPECT_NE(capturePipeline({1280, 720, 30, 20000000}).find("level=(string)4 !"), std::string::npos);
}

TEST(CameraLogic, RejectsInvalidSettings) {
    const CameraSettings invalid[] = {
        {1920, 1080, 31, 5000000}, {1920, 1080, 60, 5000000},
        {1920, 1104, 1, 1},       {1920, 1080, 30, 20000001},
        {1079, 720, 24, 1},       {1080, 719, 24, 1},
        {0, 720, 24, 1},          {1080, 720, 0, 1},
        {1080, 720, 24, 0},       {2, std::numeric_limits<std::int64_t>::max() - 1, 1, 1}};
    for (const auto& settings : invalid) {
        EXPECT_THROW(capturePipeline(settings), std::invalid_argument)
            << settings.m_width << 'x' << settings.m_height << " at " << settings.m_fps
            << " fps, " << settings.m_bitrateBps << " bps";
    }
}

TEST(CameraLogic, NamesOpticalFrameInNamespace) {
    EXPECT_EQ(opticalFrame("/"), "camera_optical_frame");
    EXPECT_EQ(opticalFrame("/lab/tb1"), "lab/tb1/camera_optical_frame");
}

TEST(CameraLogic, DetectsH264Keyframes) {
    EXPECT_TRUE(isH264Keyframe({0, 0, 1, 0x65}));
    EXPECT_TRUE(isH264Keyframe({0, 0, 0, 1, 0x67, 0, 0, 0, 1, 0x65}));
    EXPECT_FALSE(isH264Keyframe({0, 0, 1, 0x41, 0, 0, 1}));
    EXPECT_FALSE(isH264Keyframe({}));
}
