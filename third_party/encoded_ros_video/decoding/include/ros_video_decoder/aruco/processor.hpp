#pragma once

#include "ros_video_decoder/types.hpp"
#include <chrono>
#include <cstdint>
#include <functional>
#include <opencv2/aruco.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ros_video_decoder {
    using SteadyClock = std::chrono::steady_clock;

    // steady time for arrival age; ROS time for source stamps
    struct FrameTimes {
        SteadyClock::time_point m_steady;
        std::int64_t m_rosNs;
    };

    struct MarkerConfig {
        cv::Ptr<cv::aruco::Dictionary> m_dictionary;
        std::unordered_map<int, std::string> m_labels;
    };

    MarkerConfig loadConfig(const std::string& path);
    cv::Mat annotate(
        const cv::Mat& image,
        const std::vector<std::vector<cv::Point2f>>& corners,
        const std::vector<int>& ids,
        const std::vector<std::optional<std::string>>& labels
    );

    class ArucoProcessor {
      public:
        ArucoProcessor(MarkerConfig config, bool use_sim_time, ArucoOutputs outputs = {});

        VisionResult receive(
            const Image::ConstSharedPtr& frame,
            SteadyClock::time_point arrival,
            const std::function<FrameTimes()>& read_times
        );
        VisionResult poll(FrameTimes now);

      private:
        void updateClock(std::int64_t now_ns);
        std::string stampError(std::int64_t now_ns) const;

        void markStale(std::string reason);
        Image::ConstSharedPtr clearImage();
        std::optional<std::string> observation(FrameTimes now);

        MarkerConfig m_config;
        cv::Ptr<cv::aruco::DetectorParameters> m_parameters;
        bool m_useSimTime;
        ArucoOutputs m_outputs;

        std::uint64_t m_receivedCount = 0;
        std::optional<SteadyClock::time_point> m_arrival;
        std::optional<std::int64_t> m_sourceStamp;
        std::string m_frameId;
        std::uint32_t m_width = 0, m_height = 0;

        // The last accepted frame identifies duplicates until the ROS clock rewinds.
        std::optional<std::int64_t> m_lastClock, m_lastStamp;
        std::string m_lastFrameId;

        std::vector<int> m_ids;
        std::vector<std::optional<std::string>> m_labels;
        Image::ConstSharedPtr m_lastImage;

        std::string m_status = "STALE", m_reason = "waiting for an image";
        std::optional<SteadyClock::time_point> m_lastEmit;
    };
} // namespace ros_video_decoder
