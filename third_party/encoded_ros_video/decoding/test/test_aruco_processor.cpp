#include <algorithm>
#include <future>
#include <gtest/gtest.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/clock.hpp>
#include <stdexcept>

#include "ros_video_decoder/aruco/processor.hpp"
#include "ros_video_decoder/decoder.hpp"

namespace ros_video_decoder {
    using namespace std::chrono_literals;
    using nlohmann::json;

    namespace {
        constexpr std::int64_t stamp = 1700000000123456789;
        const auto arrival = SteadyClock::time_point{} + 1s;

        Image::SharedPtr imageAt(std::int64_t ns) {
            auto image = std::make_shared<Image>();
            image->header.stamp.sec = ns / 1000000000;
            image->header.stamp.nanosec = ns % 1000000000;
            image->header.frame_id = "camera_optical_frame";
            image->width = 160;
            image->height = 160;
            image->step = image->width * 3;
            image->encoding = "bgr8";
            image->data.resize(image->step * image->height, 255);

            return image;
        }

        Image::SharedPtr markerAt(
            int id, std::int64_t ns,
            cv::aruco::PREDEFINED_DICTIONARY_NAME dictionary = cv::aruco::DICT_4X4_50
        ) {
            auto image = imageAt(ns);
            cv::Mat marker;
            cv::aruco::drawMarker(cv::aruco::getPredefinedDictionary(dictionary), id, 80, marker);
            cv::Mat bgr;
            cv::cvtColor(marker, bgr, cv::COLOR_GRAY2BGR);
            cv::Mat canvas(image->height, image->width, CV_8UC3, image->data.data(), image->step);
            bgr.copyTo(canvas(cv::Rect(40, 40, 80, 80)));

            return image;
        }
    } // namespace

    TEST(ArucoProcessorTest, OverlayMatchesTheExistingOutlineAndText) {
        const cv::Mat source(160, 160, CV_8UC3, cv::Scalar::all(255));
        const std::vector<std::vector<cv::Point2f>> corners{
            {{40, 40}, {119, 40}, {119, 119}, {40, 119}},
            {{130, 5}, {150, 5}, {150, 25}, {130, 25}}
        };
        const std::vector<int> ids{7, 12};
        auto reference = source.clone();
        cv::aruco::drawDetectedMarkers(reference, corners, ids);
        cv::putText(
            reference, "7: dock", {40, 32}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 220, 0}, 2
        );
        cv::putText(
            reference, "12: unknown", {130, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 220, 0}, 2
        );

        const auto result = annotate(source, corners, ids, {std::string("dock"), std::nullopt});
        EXPECT_EQ(cv::norm(reference, result, cv::NORM_INF), 0.0);
    }

    TEST(ArucoProcessorTest, OutputsAreIndependentAndLeaveRawPixelsIntact) {
        const auto frame = markerAt(7, stamp);
        const auto raw_pixels = frame->data;
        for (bool annotated : {false, true}) {
            for (bool observations : {false, true}) {
                ArucoProcessor processor(loadConfig(""), false, {annotated, observations});
                const auto result = processor.receive(frame, arrival, [] {
                    return FrameTimes{arrival, stamp + 1};
                });
                ASSERT_EQ(bool(result.m_image), annotated);
                EXPECT_EQ(result.m_observations.has_value(), observations);
                if (result.m_image) {
                    EXPECT_EQ(result.m_image->header, frame->header);
                    EXPECT_NE(result.m_image->data, raw_pixels);
                }

                EXPECT_EQ(frame->data, raw_pixels);
            }
        }
    }

    TEST(ArucoWorkerTest, KeepsOnlyTheNewestPendingFrame) {
        auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
        const auto first = clock->now().nanoseconds();
        // hold the first callback while two frames compete for the pending slot
        std::promise<void> processing, resume;
        std::promise<std::int64_t> next;
        auto worker = ArucoWorker::create(
            "", false, {true, false}, clock,
            [&](VisionResult result) {
                if (!result.m_image) {
                    return;
                }

                const auto stamp_ns = rclcpp::Time(result.m_image->header.stamp).nanoseconds();
                if (stamp_ns == first) {
                    processing.set_value();
                    resume.get_future().wait_for(5s);
                } else {
                    next.set_value(stamp_ns);
                }
            },
            [](const std::string& error) { ADD_FAILURE() << error; }
        );
        worker->submit(imageAt(first));
        ASSERT_EQ(processing.get_future().wait_for(5s), std::future_status::ready);
        worker->submit(imageAt(first + 1));
        worker->submit(imageAt(first + 2));
        resume.set_value();
        auto received = next.get_future();
        ASSERT_EQ(received.wait_for(5s), std::future_status::ready);
        EXPECT_EQ(received.get(), first + 2);
    }

    TEST(ArucoProcessorTest, PublishesMissionEvidenceWithExactStampAndUnknownLabel) {
        ArucoProcessor processor(loadConfig(TEST_MEDIA_DIR "/markers.yaml"), false);
        constexpr auto dictionary = cv::aruco::DICT_5X5_50;
        const auto frame = markerAt(7, stamp, dictionary);
        const auto result = processor.receive(frame, arrival, []() {
            return FrameTimes{arrival, stamp + 1};
        });
        ASSERT_TRUE(result.m_image);
        ASSERT_TRUE(result.m_observations);
        EXPECT_EQ(result.m_image->header, frame->header);
        const auto observation = json::parse(*result.m_observations);
        EXPECT_EQ(observation.at("status"), "LIVE");
        EXPECT_EQ(observation.at("clock"), "ros_system");
        EXPECT_TRUE(observation.at("source_stamp_ns").is_number_integer());
        EXPECT_EQ(observation.at("source_stamp_ns").get<std::int64_t>(), stamp);
        EXPECT_EQ(observation.at("clock_now_ns").get<std::int64_t>(), stamp + 1);
        EXPECT_EQ(observation.at("ids"), json::array({7}));
        EXPECT_EQ(observation.at("labels"), json::array({"dock"}));

        const auto unknown = processor.receive(
            markerAt(12, stamp + 10, dictionary), arrival + 1ms,
            []() { return FrameTimes{arrival + 1ms, stamp + 11}; }
        );
        ASSERT_TRUE(unknown.m_observations);
        const auto unlabelled = json::parse(*unknown.m_observations);
        EXPECT_EQ(unlabelled.at("ids"), json::array({12}));
        EXPECT_EQ(unlabelled.at("labels"), json::array({nullptr}));
    }

    TEST(ArucoProcessorTest, RejectsUnknownDictionaryAndOutOfRangeId) {
        EXPECT_THROW(loadConfig(TEST_MEDIA_DIR "/unknown_dictionary.yaml"), std::invalid_argument);
        EXPECT_THROW(loadConfig(TEST_MEDIA_DIR "/out_of_range.yaml"), std::invalid_argument);
    }

    TEST(ArucoProcessorTest, ClearsOnBadEncodingAndRecoversWithFreshMarker) {
        ArucoProcessor processor(loadConfig(""), false);
        const auto first = markerAt(7, stamp);
        const auto live = processor.receive(first, arrival, [] {
            return FrameTimes{arrival, stamp};
        });
        ASSERT_TRUE(live.m_observations);
        const auto initial = json::parse(*live.m_observations);
        EXPECT_EQ(initial.at("status"), "LIVE");
        EXPECT_EQ(initial.at("ids"), json::array({7}));

        auto bad = imageAt(stamp + 1);
        bad->encoding = "unsupported";
        const auto stale = processor.receive(bad, arrival + 1ms, [] {
            return FrameTimes{arrival + 1ms, stamp + 1};
        });
        ASSERT_TRUE(stale.m_observations);
        const auto cleared = json::parse(*stale.m_observations);
        EXPECT_EQ(cleared.at("status"), "STALE");
        EXPECT_EQ(cleared.at("ids"), json::array());
        EXPECT_EQ(cleared.at("labels"), json::array());
        ASSERT_TRUE(stale.m_image);
        ASSERT_EQ(stale.m_image->data.size(), first->data.size());
        EXPECT_TRUE(std::all_of(stale.m_image->data.begin(), stale.m_image->data.end(),
                                [](auto pixel) { return pixel == 0; }));

        const auto next = markerAt(12, stamp + 2);
        const auto recovered = processor.receive(next, arrival + 2ms, [] {
            return FrameTimes{arrival + 2ms, stamp + 2};
        });
        ASSERT_TRUE(recovered.m_observations);
        const auto fresh = json::parse(*recovered.m_observations);
        EXPECT_EQ(fresh.at("status"), "LIVE");
        EXPECT_EQ(fresh.at("ids"), json::array({12}));
        ASSERT_TRUE(recovered.m_image);
        EXPECT_EQ(recovered.m_image->header, next->header);
    }

    TEST(ArucoProcessorTest, DuplicateFramesDoNotRefreshPausedSimAndClearOnlyOnce) {
        ArucoProcessor processor(loadConfig(""), true);
        const auto image = markerAt(7, stamp);
        const auto result =
            processor.receive(image, arrival, []() { return FrameTimes{arrival, stamp}; });
        ASSERT_TRUE(result.m_image);

        const auto duplicate = processor.receive(image, arrival + 1500ms, []() {
            return FrameTimes{arrival + 1500ms, stamp};
        });
        EXPECT_FALSE(duplicate.m_observations);
        auto older = imageAt(stamp - 1);
        EXPECT_FALSE(
            processor
                .receive(
                    older, arrival + 1600ms, []() { return FrameTimes{arrival + 1600ms, stamp}; }
                )
                .m_observations
        );

        const auto stale = processor.poll({arrival + 2001ms, stamp});
        ASSERT_TRUE(stale.m_image);
        ASSERT_TRUE(stale.m_observations);
        EXPECT_TRUE(
            std::all_of(stale.m_image->data.begin(), stale.m_image->data.end(), [](auto value) {
                return value == 0;
            })
        );
        EXPECT_EQ(json::parse(*stale.m_observations).at("status"), "STALE");
        EXPECT_EQ(json::parse(*stale.m_observations).at("ids"), json::array());
        EXPECT_FALSE(processor.poll({arrival + 4s, stamp}).m_image);
    }

    TEST(ArucoProcessorTest, RejectsInvalidStampsAndAcceptsNewEpochAfterClockReset) {
        ArucoProcessor processor(loadConfig(""), true);
        for (const auto invalid : {std::int64_t{0}, stamp - 3000000000, stamp + 600000000}) {
            const auto result = processor.receive(imageAt(invalid), arrival, []() {
                return FrameTimes{arrival, stamp};
            });
            EXPECT_FALSE(result.m_image);
            ASSERT_TRUE(result.m_observations);
            EXPECT_EQ(json::parse(*result.m_observations).at("status"), "STALE");
        }

        ASSERT_TRUE(
            processor.receive(
                         imageAt(stamp), arrival, []() { return FrameTimes{arrival, stamp}; }
            ).m_image
        );
        const auto reset = processor.poll({arrival + 1ms, 1000});
        ASSERT_TRUE(reset.m_observations);
        EXPECT_EQ(
            json::parse(*reset.m_observations).at("reason"),
            "ROS clock reset; waiting for a new image"
        );

        const auto next = processor.receive(imageAt(1001), arrival + 2ms, []() {
            return FrameTimes{arrival + 2ms, 1002};
        });
        ASSERT_TRUE(next.m_image);
        ASSERT_TRUE(next.m_observations);
        EXPECT_EQ(json::parse(*next.m_observations).at("status"), "NO_MARKER");
    }
} // namespace ros_video_decoder
