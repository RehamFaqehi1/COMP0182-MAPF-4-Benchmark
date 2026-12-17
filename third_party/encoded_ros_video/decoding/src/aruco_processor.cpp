#include "ros_video_decoder/aruco/processor.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <utility>

#if __has_include(<cv_bridge/cv_bridge.hpp>)
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <nlohmann/json.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

namespace ros_video_decoder {
    using namespace std::chrono_literals;

    namespace {
        cv::aruco::PREDEFINED_DICTIONARY_NAME dictionaryByName(const std::string& name) {
#define DICTIONARY(name) \
    { #name, cv::aruco::name }
            static const std::map<std::string, cv::aruco::PREDEFINED_DICTIONARY_NAME> dictionaries{
                DICTIONARY(DICT_4X4_50),         DICTIONARY(DICT_4X4_100),
                DICTIONARY(DICT_4X4_250),        DICTIONARY(DICT_4X4_1000),
                DICTIONARY(DICT_5X5_50),         DICTIONARY(DICT_5X5_100),
                DICTIONARY(DICT_5X5_250),        DICTIONARY(DICT_5X5_1000),
                DICTIONARY(DICT_6X6_50),         DICTIONARY(DICT_6X6_100),
                DICTIONARY(DICT_6X6_250),        DICTIONARY(DICT_6X6_1000),
                DICTIONARY(DICT_7X7_50),         DICTIONARY(DICT_7X7_100),
                DICTIONARY(DICT_7X7_250),        DICTIONARY(DICT_7X7_1000),
                DICTIONARY(DICT_ARUCO_ORIGINAL), DICTIONARY(DICT_APRILTAG_16h5),
                DICTIONARY(DICT_APRILTAG_25h9),  DICTIONARY(DICT_APRILTAG_36h10),
                DICTIONARY(DICT_APRILTAG_36h11)
            };
#undef DICTIONARY
            const auto found = dictionaries.find(name);
            if (found == dictionaries.end()) {
                throw std::invalid_argument("Unknown ArUco dictionary: " + name);
            }

            return found->second;
        }

        double millisecondsRounded(double seconds) {
            return std::round(seconds * 1000.0) / 1000.0;
        }
    } // namespace

    MarkerConfig loadConfig(const std::string& path) {
        if (path.empty()) {
            return {cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), {}};
        }

        const auto yaml = YAML::LoadFile(path);
        MarkerConfig config{
            cv::aruco::getPredefinedDictionary(
                dictionaryByName(yaml["marker_dictionary"].as<std::string>())
            ),
            {}
        };
        const auto labels = yaml["marker_id_to_fruit"];
        if (!labels || !labels.IsMap()) {
            throw std::invalid_argument("Marker labels must be a YAML map from marker IDs to label text");
        }

        for (const auto& entry : labels) {
            const auto id = entry.first.as<int>();
            auto label = entry.second.as<std::string>();
            const auto first = label.find_first_not_of(" \t\r\n");
            if (id < 0 || id >= config.m_dictionary->bytesList.rows || first == std::string::npos
                || entry.second.IsNull()) {
                throw std::invalid_argument("Expected an ID in the marker dictionary and a non-empty label");
            }

            label = label.substr(first, label.find_last_not_of(" \t\r\n") - first + 1);
            if (!config.m_labels.emplace(id, std::move(label)).second) {
                throw std::invalid_argument("Repeated marker ID: " + std::to_string(id));
            }
        }

        return config;
    }

    cv::Mat annotate(
        const cv::Mat& image,
        const std::vector<std::vector<cv::Point2f>>& corners,
        const std::vector<int>& ids,
        const std::vector<std::optional<std::string>>& labels
    ) {
        auto result = image.clone();
        if (!ids.empty()) {
            cv::aruco::drawDetectedMarkers(result, corners, ids);
        }

        for (std::size_t index = 0; index < ids.size(); ++index) {
            auto minimum = corners[index].front();
            for (const auto& point : corners[index]) {
                minimum.x = std::min(minimum.x, point.x);
                minimum.y = std::min(minimum.y, point.y);
            }

            cv::putText(
                result,
                std::to_string(ids[index]) + ": " + labels[index].value_or("unknown"),
                cv::Point(
                    std::max(0, static_cast<int>(minimum.x)),
                    std::max(18, static_cast<int>(minimum.y) - 8)
                ),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(0, 220, 0),
                2
            );
        }

        return result;
    }

    ArucoProcessor::ArucoProcessor(MarkerConfig config, bool use_sim_time, ArucoOutputs outputs)
        : m_config(std::move(config)),
          m_parameters(cv::aruco::DetectorParameters::create()),
          m_useSimTime(use_sim_time), m_outputs(outputs) {}

    void ArucoProcessor::markStale(std::string reason) {
        m_status = "STALE";
        m_reason = std::move(reason);
        m_ids.clear();
        m_labels.clear();
    }

    void ArucoProcessor::updateClock(std::int64_t now_ns) {
        // clock rewound; accept earlier image stamps again
        if (m_lastClock && now_ns < *m_lastClock) {
            m_sourceStamp.reset();
            m_lastStamp.reset();
            m_arrival.reset();
            m_frameId.clear();
            m_lastFrameId.clear();
            m_width = m_height = 0;
            m_lastEmit.reset();
            markStale("ROS clock reset; waiting for a new image");
        }

        m_lastClock = now_ns;
    }

    std::string ArucoProcessor::stampError(std::int64_t now_ns) const {
        if (!m_sourceStamp || *m_sourceStamp <= 0) {
            return "image timestamp is missing or zero";
        }

        if (now_ns <= 0) {
            return "ROS clock has not started";
        }

        if (*m_sourceStamp - now_ns > 500000000) {
            return "image timestamp is ahead of this ROS clock";
        }

        if (now_ns - *m_sourceStamp > 2000000000) {
            return "source image is older than 2 seconds";
        }

        return {};
    }

    std::optional<std::string> ArucoProcessor::observation(FrameTimes now) {
        m_lastEmit = now.m_steady;
        if (!m_outputs.m_observations) {
            return std::nullopt;
        }

        using nlohmann::json;
        auto labels = json::array();
        for (const auto& label : m_labels) {
            labels.push_back(label ? json(*label) : json(nullptr));
        }

        const auto received_age = m_arrival
            ? json(millisecondsRounded(
                  std::max(0.0, std::chrono::duration<double>(now.m_steady - *m_arrival).count())
              ))
            : json(nullptr);
        const auto source_age = (m_sourceStamp && *m_sourceStamp != 0 && now.m_rosNs > 0)
            ? json(millisecondsRounded(static_cast<double>(now.m_rosNs - *m_sourceStamp) / 1e9))
            : json(nullptr);
        return json(
                   {{"source_stamp_ns", m_sourceStamp ? json(*m_sourceStamp) : json(nullptr)},
                    {"frame_id", m_frameId},
                    {"image_width", m_width},
                    {"image_height", m_height},
                    {"ids", m_ids},
                    {"labels", labels},
                    {"status", m_status},
                    {"reason", m_reason},
                    {"received_count", m_receivedCount},
                    {"received_age_s", received_age},
                    {"source_age_s", source_age},
                    {"clock", m_useSimTime ? "ros_sim" : "ros_system"},
                    {"clock_now_ns", now.m_rosNs}}
        ).dump();
    }

    Image::ConstSharedPtr ArucoProcessor::clearImage() {
        if (!m_lastImage) {
            return {};
        }

        // emit one black frame to clear the stale overlay
        auto black = std::make_shared<Image>(*m_lastImage);
        std::fill(black->data.begin(), black->data.end(), 0);
        m_lastImage.reset();

        return black;
    }

    VisionResult ArucoProcessor::receive(
        const Image::ConstSharedPtr& frame,
        SteadyClock::time_point arrival,
        const std::function<FrameTimes()>& read_times
    ) {
        ++m_receivedCount;
        const auto stamp = static_cast<std::int64_t>(frame->header.stamp.sec) * 1000000000
            + frame->header.stamp.nanosec;
        std::vector<int> ids;
        std::vector<std::optional<std::string>> labels;
        Image::ConstSharedPtr annotated;
        std::string error;
        if (frame->header.frame_id.empty()) {
            error = "image frame_id is empty";
        } else if (frame->width == 0 || frame->height == 0) {
            error = "image dimensions are empty";
        } else {
            try {
                const auto bgr = cv_bridge::toCvShare(frame, "bgr8");
                std::vector<std::vector<cv::Point2f>> corners;
                cv::aruco::detectMarkers(
                    bgr->image, m_config.m_dictionary, corners, ids, m_parameters
                );
                // sort by marker ID; keep corners and labels aligned
                std::map<int, std::vector<cv::Point2f>> sorted;
                for (std::size_t index = 0; index < ids.size(); ++index) {
                    if (!sorted.emplace(ids[index], std::move(corners[index])).second) {
                        throw std::runtime_error("Detector returned duplicate marker IDs");
                    }
                }

                ids.clear();
                corners.clear();
                for (auto& entry : sorted) {
                    ids.push_back(entry.first);
                    corners.push_back(std::move(entry.second));
                    const auto label = m_config.m_labels.find(entry.first);
                    labels.push_back(
                        label == m_config.m_labels.end() ? std::nullopt
                                                      : std::make_optional(label->second)
                    );
                }

                if (m_outputs.m_annotated) {
                    annotated = cv_bridge::CvImage(
                        frame->header, "bgr8", annotate(bgr->image, corners, ids, labels)
                    ).toImageMsg();
                }
            } catch (const std::exception& caught) {
                error = std::string("image conversion/detection failed: ") + caught.what();
            }
        }

        // include detection time in the freshness check
        const auto now = read_times();
        updateClock(now.m_rosNs);
        if (error.empty() && m_lastStamp && frame->header.frame_id == m_lastFrameId
            && stamp <= *m_lastStamp) {
            return poll(now);
        }

        m_sourceStamp = stamp;
        m_frameId = frame->header.frame_id;
        m_width = frame->width;
        m_height = frame->height;
        m_arrival = arrival;
        if (error.empty()) {
            error = stampError(now.m_rosNs);
        }

        if (error.empty() && now.m_steady - arrival > 2s) {
            error = "no new image for 2 seconds";
        }

        if (!error.empty()) {
            markStale(std::move(error));

            return {clearImage(), observation(now)};
        }

        m_ids = std::move(ids);
        m_labels = std::move(labels);
        m_lastStamp = stamp;
        m_lastFrameId = m_frameId;
        m_status = m_ids.empty() ? "NO_MARKER" : "LIVE";
        m_reason = m_ids.empty() ? "no marker in this image" : "";
        m_lastImage = annotated;

        return {annotated, observation(now)};
    }

    VisionResult ArucoProcessor::poll(FrameTimes now) {
        const bool was_stale = m_status == "STALE";
        updateClock(now.m_rosNs);
        if (m_status != "STALE") {
            if (!m_arrival || now.m_steady - *m_arrival > 2s) {
                markStale("no new image for 2 seconds");
            } else if (auto error = stampError(now.m_rosNs); !error.empty()) {
                markStale(std::move(error));
            }
        }

        // report a stall immediately, then once per second
        if (m_status == "STALE"
            && (!was_stale || !m_lastEmit || now.m_steady - *m_lastEmit >= 1s)) {
            return {clearImage(), observation(now)};
        }

        return {};
    }
} // namespace ros_video_decoder
