#include "ros_video_encoder/camera.hpp"
#include "ros_video_encoder/capture.hpp"
#include <gtest/gtest.h>
#include <stdexcept>

using namespace ros_video_encoder;
using namespace std::chrono_literals;

TEST(Camera, SyntheticAccessUnitsIncludeParameterSetsAtEveryIdr) {
    // disable scene cuts to keep keyframes exactly five frames apart
    const std::string pipeline = std::string("videotestsrc num-buffers=12 ! ") +
                                 "video/x-raw,format=I420,width=64,height=64,framerate=5/1 ! " +
                                 "x264enc tune=zerolatency key-int-max=5 option-string=scenecut=0 ! " +
                                 packet_sink;
    int count = 0;
    readPackets(
        pipeline, [&] { return count < 12; },
        [&](const auto& data) {
            const bool idr = count++ % 5 == 0;
            EXPECT_EQ(isH264Keyframe(data), idr);
            if (idr) {
                bool sps = false, pps = false;
                for (size_t i = 3; i < data.size(); ++i) {
                    if (data[i - 3] == 0 && data[i - 2] == 0 && data[i - 1] == 1) {
                        sps |= (data[i] & 31) == 7;
                        pps |= (data[i] & 31) == 8;
                    }
                }

                EXPECT_TRUE(sps && pps);
            }
        });
    EXPECT_EQ(count, 12);
}

TEST(Camera, ReportsTimeoutAndCanStopAnIdlePipeline) {
    const std::string idle = "appsrc is-live=true ! appsink name=packets";
    const auto discard = [](const auto&) {};
    try {
        readPackets(idle, [] { return true; }, discard, 20ms);
        FAIL() << "Expected a timeout";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("Timed out"), std::string::npos);
    }

    EXPECT_NO_THROW(readPackets(idle, [] { return false; }, discard));
    EXPECT_THROW(readPackets(
                     "videotestsrc ! identity error-after=1 ! appsink name=packets",
                     [] { return true; }, discard),
                 std::runtime_error);
}
