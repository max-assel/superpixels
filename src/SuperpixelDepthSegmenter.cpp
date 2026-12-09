#include <superpixels/SuperpixelDepthSegmenter.h>

#include <algorithm>
#include <map>

namespace
{
// Least-squares plane y = a x + b + c z (the RANSAC convention, egocan frame: y is the depth below the camera)
// from running sums; normal() is normalize(a, -1, c), pointing up.
struct PlaneSums
{
    double xx = 0, xz = 0, zz = 0, x = 0, z = 0, xy = 0, zy = 0, y = 0;
    int n = 0;
    void add(const cv::Vec3f & p)
    {
        xx += p[0] * p[0]; xz += p[0] * p[2]; zz += p[2] * p[2]; x += p[0]; z += p[2];
        xy += p[0] * p[1]; zy += p[2] * p[1]; y += p[1]; n++;
    }
    bool normal(cv::Vec3f & out) const
    {
        if (n < 3) return false;
        Eigen::Matrix3d A;
        A << xx, x, xz,
             x, n, z,
             xz, z, zz;
        const Eigen::Vector3d b(xy, y, zy);
        Eigen::FullPivLU<Eigen::Matrix3d> lu(A);
        if (lu.rank() < 3) return false;
        const Eigen::Vector3d sol = lu.solve(b);
        const cv::Vec3f v(sol(0), -1.0f, sol(2));
        out = v / cv::norm(v);
        return std::isfinite(out[0]) && std::isfinite(out[2]);
    }
};
}  // namespace

// , const std::string & config_path
SuperpixelDepthSegmenter::SuperpixelDepthSegmenter(const rclcpp::Node::SharedPtr & node)
{
    srand(123456789); // seed random calls

    // nh_ = nh;
    node_ = node;

    tfBuffer_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
    tfListener_ = std::make_shared<tf2_ros::TransformListener>(*tfBuffer_);

    RCLCPP_INFO_STREAM(node_->get_logger(), "   params_:");

    // Floor image parameters
    params_.k_c_ = node_->get_parameter("k_c").as_int();
    params_.v_fov_ = node_->get_parameter("v_fov").as_double() * M_PI / 180.0; // Convert degrees to radians
    params_.v_offset_ = node_->get_parameter("v_offset").as_double();
    params_.h_ = (params_.v_fov_ / 2.0) - params_.v_offset_;
    RCLCPP_INFO_STREAM(node_->get_logger(), "       k_c_: " << params_.k_c_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       v_fov_: " << params_.v_fov_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       v_offset_: " << params_.v_offset_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       h_: " << params_.h_);

    // Dilation parameters
    params_.num_dilation_iterations_ = node_->get_parameter("num_dilation_iterations").as_int();
    params_.kernel_radius_ = node_->get_parameter("kernel_radius").as_int();
    RCLCPP_INFO_STREAM(node_->get_logger(), "       num_dilation_iterations_: " << params_.num_dilation_iterations_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       kernel_radius_: " << params_.kernel_radius_);

    // Superpixel algorithm parameters
    params_.num_iterations_ = node_->get_parameter("num_iterations").as_int();
    params_.num_superpixels_ = node_->get_parameter("num_superpixels").as_int();
    int num_pixels = params_.k_c_ * params_.k_c_;
    params_.step_ = sqrt(num_pixels / (double) params_.num_superpixels_); // superpixel grid interval
    params_.warm_start_ = node_->get_parameter("warm_start").as_bool();
    params_.warm_iterations_ = node_->get_parameter_or<int>("warm_iterations", 3);
    frameQueueSize_ = static_cast<size_t>(std::max(1, node_->get_parameter_or<int>("frame_queue_size", 3)));
    params_.warm_max_depth_change_ = node_->get_parameter_or<double>("warm_max_depth_change", 0.05);
    params_.constraint_ = node_->get_parameter("constraint").as_bool();
    params_.ransac_ = node_->get_parameter("ransac").as_bool();
    params_.snapping_ = node_->get_parameter("snapping").as_bool();
    params_.publish_superpixel_array_ = node_->get_parameter_or<bool>("publish_superpixel_array", false);
    params_.publish_superpixel_points_ = node_->get_parameter_or<bool>("publish_superpixel_points", false);
    params_.footprint_hull_ = node_->get_parameter_or<bool>("footprint_hull", false);
    params_.debug_pixel_counts_ = node_->get_parameter_or<bool>("debug_pixel_counts", false);
    params_.pixel_tilt_check_ = node_->get_parameter_or<bool>("pixel_tilt_check", true);
    params_.use_normals_ = node_->get_parameter_or<bool>("use_normals", true);
    params_.use_labels_ = node_->get_parameter_or<bool>("use_labels", false);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       use_labels_: " << params_.use_labels_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       use_normals_: " << params_.use_normals_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       pixel_tilt_check_: " << params_.pixel_tilt_check_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       footprint_hull_: " << params_.footprint_hull_);
    params_.connectivity_ = node_->get_parameter_or<bool>("connectivity", false);
    params_.connectivity_max_edge_dist_ = node_->get_parameter_or<double>("connectivity_max_edge_dist", 0.03);
    params_.connectivity_min_fragment_frac_ = node_->get_parameter_or<double>("connectivity_min_fragment_frac", 0.25);
    params_.connectivity_pixel_radius_ = node_->get_parameter_or<int>("connectivity_pixel_radius", 2);
    params_.density_filter_ = node_->get_parameter_or<bool>("density_filter", false);
    params_.density_eps_ = node_->get_parameter_or<double>("density_eps", 0.015);
    params_.density_min_points_ = node_->get_parameter_or<int>("density_min_points", 4);
    params_.use_floor_points_ = node_->get_parameter_or<bool>("use_floor_points", false);
    params_.foot_radius_ = node_->get_parameter_or<double>("foot_radius", 0.022);
    params_.footprint_regions_ = node_->get_parameter_or<bool>("footprint_regions", false);
    params_.footprint_resolution_ = node_->get_parameter_or<double>("footprint_resolution", 0.005);
    params_.footprint_close_radius_ = node_->get_parameter_or<double>("footprint_close_radius", 0.025);
    params_.merge_coplanar_regions_ = node_->get_parameter_or<bool>("merge_coplanar_regions", false);
    params_.merge_max_angle_ = node_->get_parameter_or<double>("merge_max_angle", 0.087);
    params_.merge_max_offset_ = node_->get_parameter_or<double>("merge_max_offset", 0.015);
    params_.merge_max_gap_ = node_->get_parameter_or<double>("merge_max_gap", 0.02);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       merge_coplanar_regions_: " << params_.merge_coplanar_regions_
                       << " (angle " << params_.merge_max_angle_ << " rad, offset " << params_.merge_max_offset_
                       << " m, gap " << params_.merge_max_gap_ << " m)");
    RCLCPP_INFO_STREAM(node_->get_logger(), "       footprint_regions_: " << params_.footprint_regions_
                       << " (resolution " << params_.footprint_resolution_ << " m, close " << params_.footprint_close_radius_
                       << " m, foot radius " << params_.foot_radius_ << " m)");
    RCLCPP_INFO_STREAM(node_->get_logger(), "       use_floor_points_: " << params_.use_floor_points_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       density_filter_: " << params_.density_filter_
                       << " (eps " << params_.density_eps_ << " m, min points " << params_.density_min_points_ << ")");
    RCLCPP_INFO_STREAM(node_->get_logger(), "       connectivity_: " << params_.connectivity_
                       << " (pixel radius " << params_.connectivity_pixel_radius_
                       << ", max edge " << params_.connectivity_max_edge_dist_
                       << " m, min fragment " << params_.connectivity_min_fragment_frac_ << ")");
    RCLCPP_INFO_STREAM(node_->get_logger(), "       num_superpixels_: " << params_.num_superpixels_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       num_iterations_: " << params_.num_iterations_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       step_: " << params_.step_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       warm_start_: " << params_.warm_start_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       constraint_: " << params_.constraint_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       ransac_: " << params_.ransac_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       snapping_: " << params_.snapping_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       publish_superpixel_array_: " << params_.publish_superpixel_array_);

    // Superpixel distance parameters
    params_.w_normal_ = node_->get_parameter("w_normal").as_double();
    params_.w_plane_dist_ = node_->get_parameter("w_plane_dist").as_double();
    params_.w_world_dist_ = node_->get_parameter("w_world_dist").as_double();
    params_.w_compact_ = node_->get_parameter("w_compact").as_double();
    RCLCPP_INFO_STREAM(node_->get_logger(), "       w_normal_: " << params_.w_normal_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       w_plane_dist_: " << params_.w_plane_dist_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       w_world_dist_: " << params_.w_world_dist_);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       w_compact_: " << params_.w_compact_);

    // RANSAC parameters
    params_.ransac_K = node_->get_parameter("ransac_K").as_int();
    params_.ransac_N = node_->get_parameter("ransac_N").as_int();
    params_.ransac_T = node_->get_parameter("ransac_T").as_double();
    RCLCPP_INFO_STREAM(node_->get_logger(), "       ransac_K: " << params_.ransac_K);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       ransac_N: " << params_.ransac_N);
    RCLCPP_INFO_STREAM(node_->get_logger(), "       ransac_T: " << params_.ransac_T);

    // Set up subscribers and publishers
    image_transport::ImageTransport it(node_);

    depth_img_topic_ =  "/floor_image";
    // std::string label_img_topic =  "/egocylinder/floor_labels";
    normal_img_topic_ = "/floor_normals";

    // nh_.getParam("depth_img_topic", depth_img_topic);
    depth_img_topic_ = node_->get_parameter("depth_image_topic").as_string();

    // // nh_.getParam("label_img_topic", label_img_topic);
    // label_img_topic = node_->get_parameter("label_image_topic").as_string();

    // nh_.getParam("normal_img_topic", normal_img_topic);
    normal_img_topic_ = node_->get_parameter("normal_image_topic").as_string();

    // rclcpp::QoS qos = rclcpp::QoS(10);

    rmw_qos_profile_t qos = rmw_qos_profile_default;
    qos.depth = 3; // TODO: Make this a parameter

    raw_depth_img_sub_.subscribe(node_.get(), depth_img_topic_, "raw", qos); // Not sure if this is right
    // raw_label_img_sub_.subscribe(it, label_img_topic, 3);
    if (params_.use_normals_)
    {
        raw_normal_img_sub_.subscribe(node_.get(), normal_img_topic_, "raw", qos);// Not sure if this is right

        msg_sync_ = std::make_shared<MsgSynchronizer>(raw_depth_img_sub_, raw_normal_img_sub_, 3); // raw_label_img_sub_,
        msg_sync_->registerCallback(std::bind(&SuperpixelDepthSegmenter::allImageCallback, this, std::placeholders::_1, std::placeholders::_2)); // , _3
    }
    else
    {
        // Depth only: the floor image alone, with no normal image to wait for.
        raw_depth_img_sub_.registerCallback(
            [this](const sensor_msgs::msg::Image::ConstSharedPtr & depth) { allImageCallback(depth, nullptr); });
    }

    if (params_.use_floor_points_)
    {
        const std::string floor_points_topic = node_->get_parameter_or<std::string>("floor_points_topic", "/floor_points");
        floor_points_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(floor_points_topic, rclcpp::QoS(3),
            [this](sensor_msgs::msg::Image::ConstSharedPtr msg)
            {
                std::lock_guard<std::mutex> lock(img_mutex_);
                floor_points_msgs_[rclcpp::Time(msg->header.stamp).nanoseconds()] = msg;
                while (floor_points_msgs_.size() > 5)
                    floor_points_msgs_.erase(floor_points_msgs_.begin());
            });
    }

    if (params_.use_labels_)
    {
        const std::string floor_labels_topic = node_->get_parameter_or<std::string>("floor_labels_topic", "/floor_labels");
        floor_labels_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(floor_labels_topic, rclcpp::QoS(3),
            [this](sensor_msgs::msg::Image::ConstSharedPtr msg)
            {
                std::lock_guard<std::mutex> lock(img_mutex_);
                floor_labels_msgs_[rclcpp::Time(msg->header.stamp).nanoseconds()] = msg;
                while (floor_labels_msgs_.size() > 5)
                    floor_labels_msgs_.erase(floor_labels_msgs_.begin());
            });
    }

    prop_depth_img_ptr_ = cv_bridge::CvImagePtr(new cv_bridge::CvImage);
    // prop_label_img_ptr_ = cv_bridge::CvImagePtr(new cv_bridge::CvImage);
    prop_normal_img_ptr_ = cv_bridge::CvImagePtr(new cv_bridge::CvImage);

    visited_ = cv::Mat(params_.k_c_, params_.k_c_, CV_8UC1, cv::Scalar(0));

    imagePreprocessor_ = new ImagePreprocessor(params_, node_);
    visualizer_ = new Visualizer(params_, node_);
    ransac_ = new Ransac(params_);
    convexHullifier_ = new ConvexHullifier(params_);
    timingPub_ = node_->create_publisher<diagnostic_msgs::msg::DiagnosticStatus>("/perception/timing", 10);

    callback_handle_ = node_->add_on_set_parameters_callback(
        std::bind(&SuperpixelDepthSegmenter::parametersCallback, this, std::placeholders::_1));    

    initTime = std::chrono::steady_clock::now();
}

void SuperpixelDepthSegmenter::log()
{
    std::ofstream logFile;
    logFile.open("/home/masselmeier3/Desktop/Research/quad_pips_experiments/timing/superpixels/superpixels/timing_log_" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(initTime.time_since_epoch()).count()) + ".csv", std::ios::out);

    float averageCleanTime = cleanTimeTaken * 1.0e-3 / static_cast<float>(numberOfCleanCalls);
    float averageFillTime = fillTimeTaken * 1.0e-3 / static_cast<float>(numberOfFillCalls);
    float averagePreprocessTime = preprocessTimeTaken * 1.0e-3 / static_cast<float>(numberOfPreprocessCalls);
    float averageSuperpixelTime = superpixelTimeTaken * 1.0e-3 / static_cast<float>(numberOfSuperpixelCalls);
    float averageRansacTime = ransacTimeTaken * 1.0e-3 / static_cast<float>(numberOfRansacCalls);
    float averageConvexHullTime = convexHullTimeTaken * 1.0e-3 / static_cast<float>(numberOfConvexHullCalls);
    float averageTotalTime = totalTimeTaken * 1.0e-3 / static_cast<float>(numberOfTotalCalls);

    logFile << "avg clean time (ms), avg fill time (ms), avg preprocess time (ms), avg superpixel time (ms), avg ransac time (ms), avg convex hull time (ms), avg total time (ms), number of calls" << std::endl;
    logFile << averageCleanTime << ", " << averageFillTime << ", " << averagePreprocessTime << ", " << averageSuperpixelTime << ", " << averageRansacTime << ", " << averageConvexHullTime << ", " << averageTotalTime << ", " << numberOfTotalCalls << std::endl;
    logFile.close();      
}

SuperpixelDepthSegmenter::~SuperpixelDepthSegmenter()
{  
    // delete tfListener_;
    delete imagePreprocessor_;
    delete visualizer_;
    delete ransac_;
    delete convexHullifier_;
}

rcl_interfaces::msg::SetParametersResult SuperpixelDepthSegmenter::parametersCallback(const std::vector<rclcpp::Parameter> &parameters)
{
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    result.reason = "success";
    for (const auto &param: parameters)
    {
        // Floor image parameters
        if (param.get_name() == "k_c")
        {
            params_.k_c_ = param.get_value<int>();
        } else if (param.get_name() == "v_fov")
        {
            params_.v_fov_ = param.get_value<double>() * M_PI / 180.0; // Convert degrees to radians (just for reading in string)
        } else if (param.get_name() == "v_offset")
        {
            params_.v_offset_ = param.get_value<double>();
        }
        params_.h_ = (params_.v_fov_ / 2.0) - params_.v_offset_;
        
        // Dilation parameters
        if (param.get_name() == "num_dilation_iterations")
        {
            params_.num_dilation_iterations_ = param.get_value<int>();
        } else if (param.get_name() == "kernel_radius")
        {
            params_.kernel_radius_ = param.get_value<int>();
        }
        
        // Superpixel algorithm parameters
        if (param.get_name() == "num_iterations")
        {
            params_.num_iterations_ = param.get_value<int>();
        } else if (param.get_name() == "num_superpixels")
        {
            params_.num_superpixels_ = param.get_value<int>();
            int num_pixels = params_.k_c_ * params_.k_c_;
            params_.step_ = sqrt(num_pixels / (double) params_.num_superpixels_); // superpixel grid interval
        } else if (param.get_name() == "warm_start")
        {
            params_.warm_start_ = param.get_value<bool>();
            warm_centers_.clear();  // carried centers may be stale
        } else if (param.get_name() == "constraint")
        {
            params_.constraint_ = param.get_value<bool>();
        } else if (param.get_name() == "ransac")
        {
            params_.ransac_ = param.get_value<bool>();
        } else if (param.get_name() == "snapping")
        {
            params_.snapping_ = param.get_value<bool>();
        }
        
        // Superpixel distance parameters
        if (param.get_name() == "w_normal")
        {
            params_.w_normal_ = param.get_value<double>();
        } else if (param.get_name() == "w_plane_dist")
        {
            params_.w_plane_dist_ = param.get_value<double>();
        } else if (param.get_name() == "w_world_dist")
        {
            params_.w_world_dist_ = param.get_value<double>();
        } else if (param.get_name() == "w_compact")
        {
            params_.w_compact_ = param.get_value<double>();
        }
        
        // RANSAC parameters
        if (param.get_name() == "ransac_K")
        {
            params_.ransac_K = param.get_value<size_t>();
        } else if (param.get_name() == "ransac_N")
        {
            params_.ransac_N = param.get_value<int>();
        } else if (param.get_name() == "ransac_T")
        {
            params_.ransac_T = param.get_value<double>();
        } 
        // else
        // {
            // RCLCPP_WARN_STREAM(node_->get_logger(), "Unknown parameter: " << param.get_name());
            // result.successful = false;
            // result.reason = "Unknown parameter";
        // }
    }

    convexHullifier_->setParams(params_);
    imagePreprocessor_->setParams(params_);
    visualizer_->setParams(params_);
    ransac_->setParams(params_);    
    return result;
}

// void SuperpixelDepthSegmenter::reconfigureCallback(superpixels::ParametersConfig &config, uint32_t level) 
// {
//     // Dilation parameters
//     params_.num_dilation_iterations_ = config.num_dilation_iterations;
//     params_.kernel_radius_ = config.kernel_radius;

//     // Superpixel algorithm parameters
//     params_.num_iterations_ = config.num_iterations;
//     params_.num_superpixels_ = config.num_superpixels;
//     int num_pixels = params_.k_c_ * params_.k_c_;
//     params_.step_ = sqrt(num_pixels / (double) params_.num_superpixels_); // superpixel grid interval
//     params_.constraint_ = config.constraint;
//     params_.ransac_ = config.ransac;
//     params_.snapping_ = config.snapping;

//     // Superpixel distance parameters
//     params_.w_normal_ = config.w_normal;
//     params_.w_plane_dist_ = config.w_plane_dist;
//     params_.w_compact_ = config.w_compact;

//     // RANSAC parameters
//     params_.ransac_K = config.ransac_K;
//     params_.ransac_N = config.ransac_N;
//     params_.ransac_T = config.ransac_T;

//     convexHullifier_->setParams(params_);
//     imagePreprocessor_->setParams(params_);
//     visualizer_->setParams(params_);
//     ransac_->setParams(params_);
// }

void SuperpixelDepthSegmenter::allImageCallback(const sensor_msgs::msg::Image::ConstSharedPtr& depth_image_msg, 
                                                // const sensor_msgs::ImageConstPtr& label_image_msg, 
                                                const sensor_msgs::msg::Image::ConstSharedPtr& normal_image_msg)
{   
    std::lock_guard<std::mutex> lock(img_mutex_);

    // RCLCPP_INFO_STREAM(node_->get_logger(), "[SuperpixelDepthSegmenter::allImageCallback]");
    // RCLCPP_INFO_STREAM(node_->get_logger(), "       time stamp: " << depth_image_msg->header.stamp.sec << "." << depth_image_msg->header.stamp.nanosec);

    pending_.push_back({depth_image_msg, normal_image_msg, std::chrono::steady_clock::now()});
    while (pending_.size() > frameQueueSize_)
        pending_.pop_front();  // the oldest unprocessed frame is dropped

    return;
}

bool SuperpixelDepthSegmenter::frameReady()
{
    std::lock_guard<std::mutex> lock(img_mutex_);
    if (pending_.empty())
        return false;
    if (!params_.use_floor_points_ && !params_.use_labels_)
        return true;
    // The floor points and labels come on their own topics, published with the floor image; give them up to 200 ms.
    const int64_t stamp = rclcpp::Time(pending_.front().depth->header.stamp).nanoseconds();
    const bool have = (!params_.use_floor_points_ || floor_points_msgs_.count(stamp) > 0) &&
                      (!params_.use_labels_ || floor_labels_msgs_.count(stamp) > 0);
    return have || std::chrono::steady_clock::now() - pending_.front().arrival > std::chrono::milliseconds(200);
}

bool SuperpixelDepthSegmenter::notReceivedDepthImage()
{
    return raw_depth_img_msg_ == nullptr;
}

// bool SuperpixelDepthSegmenter::notReceivedLabelImage()
// {
//     return (raw_label_img_msg_ == nullptr);
// }

bool SuperpixelDepthSegmenter::notReceivedNormalImage()
{
    return raw_normal_img_msg_ == nullptr;
}

bool SuperpixelDepthSegmenter::notReceivedImage()
{
    bool notReceivedDepth = notReceivedDepthImage();
    // bool notReceivedLabel = notReceivedLabelImage();
    bool notReceivedNormal = params_.use_normals_ && notReceivedNormalImage();

    if (notReceivedDepth)
        RCLCPP_WARN_STREAM(node_->get_logger(), "Not received depth image on topic: " << depth_img_topic_);

    // if (notReceivedLabel)
        // RCLCPP_WARN_STREAM(node_->get_logger(), "Not received label image.");

    if (notReceivedNormal)
        RCLCPP_WARN_STREAM(node_->get_logger(), "Not received normal image on topic: " << normal_img_topic_);

    return (notReceivedDepth || notReceivedNormal); // notReceivedLabel || 
}

void SuperpixelDepthSegmenter::run()
{
    // RCLCPP_INFO_STREAM(node_->get_logger(), "[SuperpixelDepthSegmenter::run]");

    totalBegin = std::chrono::steady_clock::now();
    lastRunOk_ = false;

    std::lock_guard<std::mutex> lock(img_mutex_);

    // The oldest pending frame is consumed, whether or not it can be segmented. Without one (the fixed-rate
    // loop of the old configuration) the last frame is segmented again.
    if (!pending_.empty())
    {
        raw_depth_img_msg_ = pending_.front().depth;
        raw_normal_img_msg_ = pending_.front().normals;
        lastArrival_ = pending_.front().arrival;  // when the synchronizer delivered this frame (hop timing)
        pending_.pop_front();
    }

    if (notReceivedImage())
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Not ready to segment, no images received yet.");
        return;
    } 
    // else
    // {
        // RCLCPP_INFO_STREAM(node_->get_logger(), "Received all images, proceeding with segmentation.");
    // }
 
    rclcpp::Time lookupTime = raw_depth_img_msg_->header.stamp;
    std::string egocan_frame = raw_depth_img_msg_->header.frame_id;
    const float ransacBefore = ransacTimeTaken;

    // The floor points of this exact frame, or pixel centers if they have not arrived.
    *params_.floor_points_ = cv::Mat();
    if (params_.use_floor_points_)
    {
        auto it = floor_points_msgs_.find(lookupTime.nanoseconds());
        if (it != floor_points_msgs_.end())
            *params_.floor_points_ = cv_bridge::toCvCopy(it->second, sensor_msgs::image_encodings::TYPE_32FC3)->image;
        else if (++floor_points_misses_ % 50 == 1)
            RCLCPP_WARN_STREAM(node_->get_logger(), "No floor points for this frame (" << floor_points_misses_
                               << " so far); back-projecting to pixel centers");
    }
    lastConnectivityMs_ = 0.0;

    // The floor labels of this exact frame (use_labels), or none: then every pixel is unknown.
    cv::Mat floor_labels;
    excluded_ = cv::Mat();
    if (params_.use_labels_)
    {
        auto it = floor_labels_msgs_.find(lookupTime.nanoseconds());
        if (it != floor_labels_msgs_.end())
            floor_labels = cv_bridge::toCvShare(it->second, sensor_msgs::image_encodings::TYPE_8UC1)->image;
        else if (++floor_labels_misses_ % 50 == 1)
            RCLCPP_WARN_STREAM(node_->get_logger(), "No floor labels for this frame (" << floor_labels_misses_
                               << " so far); segmenting without labels");
    }

    // try
    // {
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "Looking up transform from " << egocan_frame << " to odom at time " << lookupTime.seconds() << "." << lookupTime.nanoseconds());
    //     tfBuffer_->lookupTransform("odom", egocan_frame, lookupTime); // Wait for transform
    // } catch (tf2::TransformException &ex)
    // {
    //     RCLCPP_ERROR_STREAM(node_->get_logger(), "Transform error: " << ex.what());
    //     return;
    // }

    // rclcpp::Duration timeout(3, 0); // 3 seconds
    bool canTransform = tfBuffer_->canTransform("odom", egocan_frame, lookupTime);    

    if (!canTransform)
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Cannot transform from " << egocan_frame << " to odom at time " << lookupTime.seconds());
        return;
    }

    geometry_msgs::msg::TransformStamped egocanFrameToOdomFrame;
    try
    {
        egocanFrameToOdomFrame = tfBuffer_->lookupTransform("odom", egocan_frame, lookupTime); // , timeout
    }
    catch (tf2::TransformException & ex)
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "   [Visualizer::publishPlanarRegions] TF lookup failed: " << ex.what());
        return;
    }    

    try
    {
        raw_depth_img_ptr_ = cv_bridge::toCvCopy(raw_depth_img_msg_, sensor_msgs::image_encodings::TYPE_32FC1);
        // raw_label_img_ptr_ = cv_bridge::toCvCopy(raw_label_img_msg_, sensor_msgs::image_encodings::TYPE_8UC1);
        if (params_.use_normals_)
            raw_normal_img_ptr_ = cv_bridge::toCvCopy(raw_normal_img_msg_, sensor_msgs::image_encodings::TYPE_32FC3);
        else
        {
            const cv::Size size = raw_depth_img_ptr_->image.size();
            if (placeholder_normal_img_.size() != size)
                placeholder_normal_img_ = cv::Mat(size, CV_32FC3, cv::Scalar(0, -1, 0));
            raw_normal_img_ptr_ = cv_bridge::CvImagePtr(new cv_bridge::CvImage(
                raw_depth_img_msg_->header, sensor_msgs::image_encodings::TYPE_32FC3, placeholder_normal_img_));
        }

    } catch (cv_bridge::Exception& e)
    {
        RCLCPP_ERROR(node_->get_logger(), "cv_bridge exception: %s", e.what());
        return;
    }

    // raw_depth_img_ptr_->image.size() != raw_label_img_ptr_->image.size() || 
    //  || raw_label_img_ptr_->image.size() != raw_normal_img_ptr_->image.size()
    if (raw_depth_img_ptr_->image.size() != raw_normal_img_ptr_->image.size()) 
    {
        RCLCPP_ERROR(node_->get_logger(), "Image sizes do not match.");
        return;
    }

    cleanBegin = std::chrono::steady_clock::now();

    cv::Mat raw_depth_img = raw_depth_img_ptr_->image;
    // cv::Mat raw_label_img = raw_label_img_ptr_->image;
    cv::Mat raw_normal_img = raw_normal_img_ptr_->image;

    // Pre-processing
    // calculateStep(raw_depth_img);

    // Health check
    // healthCheck(raw_depth_img, raw_label_img, raw_normal_img);

    // RCLCPP_INFO_STREAM(node_->get_logger(), "Cleaning images ...");

    // Clean images
    cv::Mat cleaned_depth_img, cleaned_normal_img; // cleaned_label_img, 
    imagePreprocessor_->cleanImages(raw_depth_img, raw_normal_img, // raw_label_img,  
                                    cleaned_depth_img, cleaned_normal_img, visited_); // cleaned_label_img, 

    // RCLCPP_INFO_STREAM(node_->get_logger(), " after cleaning, (480, 480) is: " << cleaned_depth_img.at<float>(480, 480));

    if (params_.debug_pixel_counts_)
    {
        lastCounts_.clear();
        realMask_ = cleaned_depth_img > 0;
        lastCounts_["px_valid"] = cv::countNonZero(realMask_);
        lastCounts_["px_floor"] = cv::countNonZero(raw_depth_img > 1e-6);  // any depth, before the validity check
    }
    cleanEnd = std::chrono::steady_clock::now();
    cleanTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(cleanEnd - cleanBegin).count();
    numberOfCleanCalls++;

    // int64_t clean_total_time = std::chrono::duration_cast<std::chrono::microseconds>(cleanEnd - cleanBegin).count();
    // double clean_total_time_sec = 1.0e-6 * clean_total_time; 

    // RCLCPP_INFO_STREAM(node_->get_logger(), "Filling images ...");

    fillBegin = std::chrono::steady_clock::now();

    {
        const auto & t = egocanFrameToOdomFrame.transform;
        egocanToOdom_ = Eigen::Translation3d(t.translation.x, t.translation.y, t.translation.z)
                        * Eigen::Quaterniond(t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z);
    }
    double default_height = egocanFrameToOdomFrame.transform.translation.z; //   - 0.05
    // double default_height = 0.575;

    // RCLCPP_INFO_STREAM(node_->get_logger(), "   Default height for filling: " << default_height);

    cv::Mat filled_depth_img, filled_normal_img; // filled_label_img, 
    imagePreprocessor_->fillInImage(cleaned_depth_img, cleaned_normal_img, visited_, // cleaned_label_img, 
                                    filled_depth_img, filled_normal_img, default_height); // , raw_depth_img_ptr_, filled_label_img, 

    // RCLCPP_INFO_STREAM(node_->get_logger(), " after filling, (480, 480) is: " << filled_depth_img.at<float>(480, 480));

    fillEnd = std::chrono::steady_clock::now();
    fillTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(fillEnd - fillBegin).count();
    numberOfFillCalls++;

    // int64_t fill_total_time = std::chrono::duration_cast<std::chrono::microseconds>(fillEnd - fillBegin).count();
    // double fill_total_time_sec = 1.0e-6 * fill_total_time;

    // Health check
    // healthCheck(cleaned_depth_img, cleaned_label_img, cleaned_normal_img);

    preprocessBegin = std::chrono::steady_clock::now();

    // RCLCPP_INFO_STREAM(node_->get_logger(), "Preprocessing images ...");

    // Pre-processing
    imagePreprocessor_->preprocessImages(filled_depth_img, filled_normal_img, // filled_label_img, 
                                            preprocessed_depth_img, preprocessed_normal_img); // preprocessed_label_img, 

    // RCLCPP_INFO_STREAM(node_->get_logger(), " after preprocessing, (480, 480) is: " << preprocessed_depth_img.at<float>(480, 480));

    // Steppability: passable (2), non-passable (1) and duckable (4) pixels leave every region: invalid from here on.
    // Unknown (0) and steppable (3) pixels stay, under the geometric checks only.
    if (!floor_labels.empty() && floor_labels.size() == preprocessed_depth_img.size())
    {
        excluded_ = (floor_labels == 1) | (floor_labels == 2) | (floor_labels == 4);
        excluded_ /= 255;
        preprocessed_depth_img.setTo(0.0f, excluded_);
        cv::integral(excluded_, excludedIntegral_, CV_32S);
        if (params_.debug_pixel_counts_)
        {
            lastCounts_["px_label_excluded"] = cv::countNonZero(excluded_ & realMask_);
            lastCounts_["px_label_unknown"] = cv::countNonZero((floor_labels == 0) & realMask_);
            lastCounts_["px_label_steppable"] = cv::countNonZero((floor_labels == 3) & realMask_);
        }
    }

    preprocessEnd = std::chrono::steady_clock::now();
    // int64_t preprocess_total_time = std::chrono::duration_cast<std::chrono::microseconds>(preprocessEnd - preprocessBegin).count();
    // double preprocess_total_time_sec = 1.0e-6 * preprocess_total_time;
    preprocessTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(preprocessEnd - preprocessBegin).count();
    numberOfPreprocessCalls++;

    // Health check
    // healthCheck(preprocessed_depth_img, preprocessed_label_img, preprocessed_normal_img);

    superpixelBegin = std::chrono::steady_clock::now();

    // RCLCPP_INFO_STREAM(node_->get_logger(), "Clearing ...");

    // Clear data
    reset_data(preprocessed_depth_img, preprocessed_normal_img); // preprocessed_label_img, 

    // RCLCPP_INFO_STREAM(node_->get_logger(), "Generating superpixels ...");

    // Generate superpixels
    generateSuperpixels(preprocessed_depth_img, preprocessed_normal_img); // preprocessed_label_img, 
    const bool warmFrame = warm_frame_;

    superpixelEnd = std::chrono::steady_clock::now();
    superpixelTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(superpixelEnd - superpixelBegin).count();
    numberOfSuperpixelCalls++;
    // int64_t superpixel_total_time = std::chrono::duration_cast<std::chrono::microseconds>(superpixelEnd - superpixelBegin).count();
    // double superpixel_total_time_sec = 1.0e-6 * superpixel_total_time;

    // Calculate convex hulls
    const size_t clustersBeforeHull = centers_.size();
    convexHullBegin = std::chrono::steady_clock::now();
    convexHullifier_->run(centers_, center_counts_, superpixels_, superpixel_projections_, 
                            superpixel_convex_hulls_, egocan_to_region_rotations_, preprocessed_depth_img);
    if (params_.warm_start_)
        saveWarmCenters();
    convexHullEnd = std::chrono::steady_clock::now();
    convexHullTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(convexHullEnd - convexHullBegin).count();
    numberOfConvexHullCalls++;
    // int64_t convex_hull_total_time = std::chrono::duration_cast<std::chrono::microseconds>(convexHullEnd - convexHullBegin).count();
    // double convex_hull_total_time_sec = 1.0e-6 * convex_hull_total_time;

    // RCLCPP_INFO_STREAM(node_->get_logger(),  "Timing ---- \n" << 
    //                             "   Image cleaning took: " << clean_total_time_sec << " seconds, \n" <<
    //                             "   Image filling took: " << fill_total_time_sec << " seconds, \n" <<
    //                             "   Image preprocessing took " << preprocess_total_time_sec << " seconds, \n" <<
    //                             "   Superpixels took " << superpixel_total_time_sec << " seconds, \n" << 
    //                             // "   Region splitting took " << region_split_total_time_sec << " seconds, \n" <<
    //                             "   Convex hulls took " << convex_hull_total_time_sec << " seconds, \n" <<
    //                             "   Number of superpixels: " << centers_.size() << "\n" <<
    //                             "   Total: " << clean_total_time_sec + fill_total_time_sec + preprocess_total_time_sec + superpixel_total_time_sec + convex_hull_total_time_sec << " seconds");


    totalEnd = std::chrono::steady_clock::now();
    totalTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(totalEnd - totalBegin).count();
    numberOfTotalCalls++;

    auto ms = [](auto begin, auto end) { return std::chrono::duration<double, std::milli>(end - begin).count(); };
    const double ransacMs = (ransacTimeTaken - ransacBefore) * 1.0e-3;
    const double superpixelMs = ms(superpixelBegin, superpixelEnd);
    lastStageMs_ = {{"clean_ms", ms(cleanBegin, cleanEnd)},
                    {"fill_ms", ms(fillBegin, fillEnd)},
                    {"preprocess_ms", ms(preprocessBegin, preprocessEnd)},
                    {"slic_ms", superpixelMs - ransacMs - lastConnectivityMs_},
                    {"ransac_ms", ransacMs},
                    {"connectivity_ms", lastConnectivityMs_},
                    {"hull_ms", ms(convexHullBegin, convexHullEnd)},
                    {"segment_total_ms", ms(totalBegin, totalEnd)},
                    {"slic_iterations", static_cast<double>(warmFrame ? params_.warm_iterations_ : params_.num_iterations_)},
                    {"warm_frame", warmFrame ? 1.0 : 0.0}};
    if (params_.debug_pixel_counts_)
    {
        double hulled = 0.0;
        for (const auto & pixels : superpixels_)
            for (const auto & p : pixels)
                hulled += realMask_.at<uint8_t>(p.y, p.x) ? 1.0 : 0.0;
        lastCounts_["px_hull"] = hulled;  // in superpixels that survive the hull step (>= 10 points, centroid valid)
        lastCounts_["clusters"] = static_cast<double>(clustersBeforeHull);
        lastCounts_["clusters_hull"] = static_cast<double>(centers_.size());
        for (const auto & kv : lastCounts_)
            lastStageMs_[kv.first] = kv.second;
    }
    lastStamp_ = lookupTime;
    lastRunOk_ = true;
    // RCLCPP_INFO_STREAM(node_->get_logger(),  "Loop done");

    return;
}

void SuperpixelDepthSegmenter::visualize()
{
    // RCLCPP_INFO_STREAM(node_->get_logger(),  "Visualization start");

    if (preprocessed_depth_img.empty() || preprocessed_normal_img.empty())
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Cannot visualize, preprocessed images are empty.");
        return;
    }

    if (raw_depth_img_ptr_ == nullptr || raw_normal_img_ptr_ == nullptr)
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Cannot visualize, raw image pointers are null.");
        return;
    }

    if (centers_.empty() || clusters_.empty() || center_counts_.empty())
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Cannot visualize, superpixel data is empty.");
        return;
    }

    if (superpixel_projections_.empty() || superpixel_convex_hulls_.empty() || egocan_to_region_rotations_.empty())
    {
        RCLCPP_WARN_STREAM(node_->get_logger(), "Cannot visualize, superpixel region data is empty.");
        return;
    }

    // Visualize
    // visBegin = std::chrono::steady_clock::now();
    const auto publishBegin = std::chrono::steady_clock::now();
    visualizer_->visualize(preprocessed_depth_img, 
                            preprocessed_normal_img,
                            raw_depth_img_ptr_,
                            raw_normal_img_ptr_,
                            centers_,
                            clusters_,
                            center_counts_,
                            superpixel_projections_,
                            superpixel_convex_hulls_,
                            egocan_to_region_rotations_);

    // One timing record per published frame: the segmentation stages of the last run() plus publishing.
    if (!lastStageMs_.empty())
    {
        diagnostic_msgs::msg::DiagnosticStatus timing;
        timing.name = "superpixels";
        timing.hardware_id = std::to_string(lastStamp_.nanoseconds());  // time of the data, for matching
        auto stages = lastStageMs_;
        stages["publish_ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - publishBegin).count();
        // Parts of publish_ms (not added to the total again: the summaries skip keys ending in _part_ms).
        stages["regions_part_ms"] = visualizer_->lastRegionsMs;
        stages["gridmap_part_ms"] = visualizer_->lastGridMapMs;
        stages["message_part_ms"] = visualizer_->lastMessageMs;
        stages["total_ms"] = stages["segment_total_ms"] + stages["publish_ms"];
        for (const auto & [key, value] : stages)
        {
            diagnostic_msgs::msg::KeyValue kv;
            kv.key = key;
            kv.value = std::to_string(value);
            timing.values.push_back(kv);
        }
        // Hop timing (benchmarking): monotonic end of this stage's work and its start (end - total_ms), so the evaluator
        // can chain stages by the data's stamp and split latency into compute, waiting and transport.
        {
            const double t_end_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            for (const auto & [key, value] : {std::make_pair("t_end_ms", t_end_ms), std::make_pair("t_begin_ms", std::chrono::duration<double, std::milli>(totalBegin.time_since_epoch()).count()), std::make_pair("t_recv_ms", std::chrono::duration<double, std::milli>(lastArrival_.time_since_epoch()).count())})
            {
                diagnostic_msgs::msg::KeyValue kv;
                kv.key = key;
                kv.value = std::to_string(value);
                timing.values.push_back(kv);
            }
        }
        timingPub_->publish(timing);
    }
    // visEnd = std::chrono::steady_clock::now();
    // int64_t vis_total_time = std::chrono::duration_cast<std::chrono::microseconds>(visEnd - visBegin).count();
    // double vis_total_time_sec = 1.0e-6 * vis_total_time;
    // *node_->get_clock(), 3,
    // RCLCPP_INFO_STREAM(node_->get_logger(),  "Visualization done");

}


void SuperpixelDepthSegmenter::reset_data(const cv::Mat & depth_image,
                                            // const cv::Mat & label_image,
                                            const cv::Mat & normal_image)
{
    clusters_ = cv::Mat(depth_image.size(), CV_32S, cv::Scalar(-1)); // 32-bit signed integer
    distances_ = cv::Mat(depth_image.size(), CV_64F, cv::Scalar(std::numeric_limits<double>::max())); // 64-bit floating-point

    centers_.clear();
    center_counts_.clear();
    superpixels_.clear();
    superpixel_projections_.clear();
    superpixel_convex_hulls_.clear();
    egocan_to_region_rotations_.clear();

    warm_frame_ = params_.warm_start_ && !warm_centers_.empty();
    if (warm_frame_)
        warmStartCenters(depth_image, normal_image);
    else
        init_data(depth_image, normal_image); // label_image,
    initialized_ = true;
}

void SuperpixelDepthSegmenter::init_data(const cv::Mat & depth_image,
                                        //  const cv::Mat & label_image,
                                         const cv::Mat & normal_image)
{
    /* One center per seeding-grid point that lands on a valid pixel. */
    for (int r = params_.step_; r < depth_image.rows - (params_.step_ / 2); r += params_.step_)
    {
        for (int c = params_.step_; c < depth_image.cols - (params_.step_ / 2); c += params_.step_)
        {
            std::vector<double> center;
            if (seedCenter(depth_image, normal_image, cv::Point(c, r), center))
            {
                centers_.push_back(center);
                center_counts_.push_back(0);
            }
        }
    }
}

bool SuperpixelDepthSegmenter::seedCenter(const cv::Mat & depth_image, const cv::Mat & normal_image,
                                          const cv::Point & grid_point, std::vector<double> & center)
{
    /* Move to the local centroid; skip if it is not a valid pixel. */
    const cv::Point seed = findCentroid(depth_image, normal_image, grid_point); // label_image,
    if (!isPixelValid(depth_image, normal_image, seed, params_.k_c_, params_.pixel_tilt_check_)) // label_image,
        return false;
    const float depth = depth_image.at<float>(seed.y, seed.x);
    const cv::Vec3f normal = params_.use_normals_ ? normal_image.at<cv::Vec3f>(seed.y, seed.x)
                                                  : fitSeedNormal(depth_image, normal_image, seed, std::max(2, params_.step_ / 4));
    center = {(double) seed.x, (double) seed.y, depth, normal.val[0], normal.val[1], normal.val[2],
              (double) next_center_id_++};
    return true;
}

/*
*   Warm start: carry last frame's centers (stored in odom) into this frame's floor image.
*
*   Each center is reprojected through the current egocan pose (the inverse of pixelToEgocanFrame)
*   and dropped if it leaves the image, lands on an invalid pixel, or that pixel's depth changed by
*   more than warm_max_depth_change_ (the surface it described is gone). Centers closer than half
*   a grid step merge, keeping the older id. New centers spawn on the seeding grid wherever no
*   center is within a grid step, so newly seen terrain is covered.
*/
void SuperpixelDepthSegmenter::warmStartCenters(const cv::Mat & depth_image, const cv::Mat & normal_image)
{
    const Eigen::Isometry3d odomToEgocan = egocanToOdom_.inverse();
    const double scale = params_.h_ * params_.k_c_ / 2.0;  // floor pixels per unit of x / y
    for (const auto & warm : warm_centers_)
    {
        const Eigen::Vector3d p = odomToEgocan * warm.point;
        if (p.y() <= 1e-3)
            continue;  // not below the camera any more
        const cv::Point pixel(static_cast<int>(std::floor(p.x() * scale / p.y() + params_.k_c_ / 2)),
                              static_cast<int>(std::floor(p.z() * scale / p.y() + params_.k_c_ / 2)));
        if (!isPixelValid(depth_image, normal_image, pixel, params_.k_c_, params_.pixel_tilt_check_))
            continue;
        const float depth = depth_image.at<float>(pixel.y, pixel.x);
        if (std::abs(depth - p.y()) > params_.warm_max_depth_change_)
            continue;
        const Eigen::Vector3d n = odomToEgocan.linear() * warm.normal;
        bool merged = false;
        for (const auto & other : centers_)  // older ids come first: warm_centers_ is in center order
        {
            if (std::hypot(other[0] - pixel.x, other[1] - pixel.y) < params_.step_ / 2.0)
            {
                merged = true;
                break;
            }
        }
        if (merged)
            continue;
        centers_.push_back({(double) pixel.x, (double) pixel.y, depth, n.x(), n.y(), n.z(), warm.id});
        center_counts_.push_back(0);
    }

    const size_t carried = centers_.size();
    for (int r = params_.step_; r < depth_image.rows - (params_.step_ / 2); r += params_.step_)
    {
        for (int c = params_.step_; c < depth_image.cols - (params_.step_ / 2); c += params_.step_)
        {
            bool covered = false;
            for (size_t j = 0; j < carried && !covered; j++)
                covered = std::hypot(centers_[j][0] - c, centers_[j][1] - r) < params_.step_;
            std::vector<double> center;
            if (!covered && seedCenter(depth_image, normal_image, cv::Point(c, r), center))
            {
                centers_.push_back(center);
                center_counts_.push_back(0);
            }
        }
    }
}

/* Store this frame's centers in odom for the next frame's warm start. */
void SuperpixelDepthSegmenter::saveWarmCenters()
{
    std::vector<std::pair<double, WarmCenter>> saved;
    for (size_t j = 0; j < centers_.size(); j++)
    {
        if (center_counts_[j] == 0)
            continue;
        cv::Vec3f egocanPt;
        pixelToEgocanFrame(egocanPt, cv::Point(centers_[j][0], centers_[j][1]), centers_[j][2], params_);
        const Eigen::Vector3d normal(centers_[j][3], centers_[j][4], centers_[j][5]);
        saved.push_back({centers_[j][CENTER_ID],
                         {egocanToOdom_ * Eigen::Vector3d(egocanPt[0], egocanPt[1], egocanPt[2]),
                          egocanToOdom_.linear() * normal.normalized(), centers_[j][CENTER_ID]}});
    }
    // Oldest ids first, so they win merges in the next frame.
    std::sort(saved.begin(), saved.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
    warm_centers_.clear();
    for (const auto & s : saved)
        warm_centers_.push_back(s.second);
}

cv::Vec3f SuperpixelDepthSegmenter::fitSeedNormal(const cv::Mat & depth_image, const cv::Mat & normal_image,
                                                  const cv::Point & seed, int radius)
{
    PlaneSums sums;
    for (int r = seed.y - radius; r <= seed.y + radius; r++)
        for (int c = seed.x - radius; c <= seed.x + radius; c++)
        {
            const cv::Point p(c, r);
            if (!isPixelValid(depth_image, normal_image, p, params_.k_c_, params_.pixel_tilt_check_))
                continue;
            cv::Vec3f pt;
            pixelToEgocanFrame(pt, p, depth_image.at<float>(r, c), params_);
            sums.add(pt);
        }
    cv::Vec3f normal(0, -1, 0);
    sums.normal(normal);
    return normal;
}

cv::Point SuperpixelDepthSegmenter::findCentroid(const cv::Mat & depth_image, 
                                                        // const cv::Mat & label_image,
                                                        const cv::Mat & normal_image,
                                                        const cv::Point & og_center)
{
    cv::Point centroid(0, 0);
    int count = 0;

    int delta = params_.step_ / 4; // 5;

    for (int d = 0; d < delta; d++)
    {
        for (int r = og_center.y - delta; r <= og_center.y + delta; r++)
        {
            for (int c = og_center.x - delta; c <= og_center.x + delta; c++)
            {
                cv::Point current(c, r);

                if (!isPixelValid(depth_image, normal_image, current, params_.k_c_, params_.pixel_tilt_check_)) // label_image, 
                {
                    continue;
                } else
                {
                    centroid.x += c;
                    centroid.y += r;
                    count++;
                }
            }
        }

        if (count > 0)
        {
            centroid.x /= count;
            centroid.y /= count;
        } else
        {
            return cv::Point(-1, -1);
        }
    }

    // find the valid pixel closest to the centroid
    cv::Point loc_min(-1, -1);
    double min_dist = std::numeric_limits<double>::max();
    for (int d = 0; d < delta; d++)
    {
        for (int r = og_center.y - delta; r <= og_center.y + delta; r++)
        {
            for (int c = og_center.x - delta; c <= og_center.x + delta; c++)
            {
                cv::Point current(c, r);

                if (!isPixelValid(depth_image, normal_image, current, params_.k_c_, params_.pixel_tilt_check_)) // label_image, 
                {
                    continue;
                } else
                {
                    double dist = sqrt(pow(current.x - centroid.x, 2) + pow(current.y - centroid.y, 2));

                    if (dist < min_dist)
                    {
                        min_dist = dist;
                        loc_min = current;
                    }
                }
            }
        }

        if (isPixelInBounds(params_.k_c_, loc_min))
        {
            break;
        }
    }

    return loc_min;
}

cv::Point SuperpixelDepthSegmenter::findLocalMinimum(const cv::Mat & depth_image, 
                                                        // const cv::Mat & label_image,
                                                        const cv::Mat & normal_image,
                                                        const cv::Point & og_center)
{
    // double min_grad = std::numeric_limits<double>::max();
    cv::Point loc_min(-1, -1);
    // const cv::Point og_center = loc_min; 

    int delta = params_.step_ / 4; // 5;

    for (int d = 0; d < delta; d++)
    {
        for (int r = og_center.y - delta; r <= og_center.y + delta; r++)
        {
            for (int c = og_center.x - delta; c <= og_center.x + delta; c++)
            {
                cv::Point current(c, r);

                // if (!isPixelInBounds(depth_image, current))
                // {
                //     continue;
                // }

                // double grad = sqrt(pow(color.val[0] - center_color.val[0], 2) +
                //                    pow(color.val[1] - center_color.val[1], 2) +
                //                    pow(color.val[2] - center_color.val[2], 2));

                if (!isPixelValid(depth_image, normal_image, current, params_.k_c_, params_.pixel_tilt_check_)) // label_image, 
                {
                    continue;
                } else
                {
                    float depth = depth_image.at<float>(current.y, current.x);

                    if (isPixelInBounds(params_.k_c_, loc_min)) // have found a valid pixel in the region, can compare now
                    {
                        if (depth < depth_image.at<float>(loc_min.y, loc_min.x))
                        {
                            loc_min = cv::Point(c, r);
                        }
                    } else // have not found a valid pixel in the region yet
                    {
                        loc_min = cv::Point(c, r);
                    }
                }
            }
        }

        if (isPixelInBounds(params_.k_c_, loc_min))
        {
            break;
        }
    }

    return loc_min;
}

void SuperpixelDepthSegmenter::updateCenters(const cv::Mat & depth_image,
                                             const cv::Mat & normal_image)
{
    cv::Point current, center, new_center;
    float depth;
    cv::Vec3f normal;
    cv::Vec3f candidate_normal;
    int cluster_id;

    /* Clear the center values. */
    for (size_t j = 0; j < centers_.size(); j++) 
    {
        centers_[j][0] = 0; // x
        centers_[j][1] = 0; // y
        centers_[j][2] = 0; // depth
        centers_[j][3] = 0; // normal x
        centers_[j][4] = 0; // normal y
        centers_[j][5] = 0; // normal z
        center_counts_[j] = 0;
    }

    superpixels_ = std::vector<std::vector<cv::Point>>(centers_.size());
    std::vector<PlaneSums> planeSums(params_.use_normals_ ? 0 : centers_.size());
    /* Compute the new cluster centers. */
    for (int r = 0; r < depth_image.rows; r++) 
    {
        for (int c = 0; c < depth_image.cols; c++) 
        {            
            current = cv::Point(c, r);
            
            cluster_id = clusters_.at<int>(r, c);

            if (cluster_id != -1) 
            {
                float depth = depth_image.at<float>(r, c);
                cv::Vec3f normal = normal_image.at<cv::Vec3f>(r, c);

                centers_[cluster_id][0] += c;
                centers_[cluster_id][1] += r;
                centers_[cluster_id][2] += depth;
                centers_[cluster_id][3] += normal.val[0];
                centers_[cluster_id][4] += normal.val[1];
                centers_[cluster_id][5] += normal.val[2];
                if (!params_.use_normals_)
                {
                    cv::Vec3f pt;
                    pixelToEgocanFrame(pt, current, depth, params_);
                    planeSums[cluster_id].add(pt);
                }
                
                center_counts_[cluster_id] += 1; 

                superpixels_[cluster_id].push_back(current);
            }
        }
    }     

    /* Normalize the clusters. */
    // RCLCPP_INFO_STREAM(node_->get_logger(), "       Normalizing clusters ...");
    for (size_t j = 0; j < centers_.size(); j++) 
    {
        if (center_counts_[j] == 0) 
        {
            RCLCPP_INFO_STREAM(node_->get_logger(), "           Center " << j << " is empty.");
            continue;
        }

        // RCLCPP_INFO_STREAM(node_->get_logger(), "           Center " << j << ", count: " << center_counts_[j]);

        // Average
        centers_[j][0] /= center_counts_[j];
        centers_[j][1] /= center_counts_[j];
        centers_[j][2] /= center_counts_[j];
        centers_[j][3] /= center_counts_[j];
        centers_[j][4] /= center_counts_[j];
        centers_[j][5] /= center_counts_[j];

        // Round pixel
        centers_[j][0] = int(round(centers_[j][0]));
        centers_[j][1] = int(round(centers_[j][1]));

        // Re-normalize (depth only: the plane through the cluster's own points instead of the mean normal)
        cv::Vec3f normal = cv::Vec3f(centers_[j][3], centers_[j][4], centers_[j][5]);
        cv::Vec3f re_normal = normal / cv::norm(normal);
        if (!params_.use_normals_ && !planeSums[j].normal(re_normal))
            re_normal = cv::Vec3f(0, -1, 0);
        centers_[j][3] = re_normal.val[0];
        centers_[j][4] = re_normal.val[1];
        centers_[j][5] = re_normal.val[2];
    }

    /* Snap clusters to nearest pixel */
    // RCLCPP_INFO_STREAM(node_->get_logger(), "       Refining via RANSAC ...");
    for (size_t j = 0; j < centers_.size(); j++) 
    {
        if (center_counts_[j] == 0) 
        {
            continue;
        }

        // RCLCPP_INFO_STREAM(node_->get_logger(), "       [" << j << "]: ");

        // RCLCPP_INFO_STREAM(node_->get_logger(), "           superpixels size: " << superpixels_[j].size());

        if (params_.snapping_)
        {
            center = cv::Point(centers_[j][0], centers_[j][1]);
            new_center = findClosestPixel(j, center, depth_image, normal_image); // label_image, 
            depth = depth_image.at<float>(new_center.y, new_center.x);
            centers_[j][0] = new_center.x;
            centers_[j][1] = new_center.y;
            centers_[j][2] = depth;
            if (params_.use_normals_)  // depth only: keep the cluster's plane normal
            {
                normal = normal_image.at<cv::Vec3f>(new_center.y, new_center.x);
                centers_[j][3] = normal.val[0];
                centers_[j][4] = normal.val[1];
                centers_[j][5] = normal.val[2];
            }
        }

        if (params_.ransac_)
        {
            // refine normal via RANSAC
            // RCLCPP_INFO_STREAM(node_->get_logger(), "           pixel: " << centers_[j][0] << ", " << centers_[j][1]);
            // RCLCPP_INFO_STREAM(node_->get_logger(), "           depth: " << centers_[j][2]);
            // RCLCPP_INFO_STREAM(node_->get_logger(), "           normal: " << centers_[j][3] << ", " << centers_[j][4] << ", " << centers_[j][5]);
            // RCLCPP_INFO_STREAM(node_->get_logger(), "           counts: " << center_counts_[j]);
            
            ransacBegin = std::chrono::steady_clock::now();

            cv::Vec3f normal = cv::Vec3f(centers_[j][3], centers_[j][4], centers_[j][5]);
            candidate_normal = ransac_->run(superpixels_[j], depth_image, normal);
            // RCLCPP_INFO_STREAM(node_->get_logger(), "           post-ransac normal: " << candidate_normal.val[0] << ", " << candidate_normal.val[1] << ", " << candidate_normal.val[2]);

            centers_[j][3] = candidate_normal.val[0];
            centers_[j][4] = candidate_normal.val[1];
            centers_[j][5] = candidate_normal.val[2];

            ransacEnd = std::chrono::steady_clock::now();
            ransacTimeTaken += std::chrono::duration_cast<std::chrono::microseconds>(ransacEnd - ransacBegin).count();
            numberOfRansacCalls++;
        }
    }
}

/*
*   Split every cluster into components of pixels that are neighbors in the image (within
*   connectivity_pixel_radius_, which bridges the empty pixels of the sparse floor image) and
*   within connectivity_max_edge_dist_ in 3D, so a cluster can no longer span a gap or a step edge.
*   Each cluster keeps its largest component. Other components (fragments) join the neighboring
*   cluster they share the most 3D-close edges with; a fragment touching no cluster becomes a
*   new cluster if it is large enough, and is dropped otherwise.
*/
void SuperpixelDepthSegmenter::enforceConnectivity(const cv::Mat & depth_image)
{
    const int rows = depth_image.rows, cols = depth_image.cols;
    const double maxEdgeSq = params_.connectivity_max_edge_dist_ * params_.connectivity_max_edge_dist_;

    // 3D point of every labeled pixel.
    cv::Mat points(depth_image.size(), CV_32FC3, cv::Scalar(0, 0, 0));
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            if (clusters_.at<int>(r, c) != -1)
                pixelToEgocanFrame(points.at<cv::Vec3f>(r, c), cv::Point(c, r), depth_image.at<float>(r, c), params_);
    auto close3d = [&](int r1, int c1, int r2, int c2) {
        const cv::Vec3f d = points.at<cv::Vec3f>(r1, c1) - points.at<cv::Vec3f>(r2, c2);
        return d.dot(d) <= maxEdgeSq;
    };
    // Steppability: two pixels connect only if no excluded-label pixel lies on the pixel line between them.
    const bool labels = !excluded_.empty();
    auto close = [&](int r1, int c1, int r2, int c2) {
        return close3d(r1, c1, r2, c2) && !(labels && lineBlocked(cv::Point(c1, r1), cv::Point(c2, r2)));
    };
    // Neighbor offsets within the pixel radius (a square window, excluding the pixel itself).
    std::vector<cv::Point> offsets;
    const int radius = std::max(1, params_.connectivity_pixel_radius_);
    for (int dy = -radius; dy <= radius; dy++)
        for (int dx = -radius; dx <= radius; dx++)
            if (dx != 0 || dy != 0) offsets.emplace_back(dx, dy);

    // Label components: same cluster, image neighbors, close in 3D.
    cv::Mat component(depth_image.size(), CV_32S, cv::Scalar(-1));
    std::vector<std::vector<cv::Point>> componentPixels;
    std::vector<int> componentCluster;
    for (int r = 0; r < rows; r++)
    {
        for (int c = 0; c < cols; c++)
        {
            const int cluster = clusters_.at<int>(r, c);
            if (cluster == -1 || component.at<int>(r, c) != -1) continue;
            const int id = static_cast<int>(componentPixels.size());
            componentPixels.emplace_back();
            componentCluster.push_back(cluster);
            std::vector<cv::Point> stack{cv::Point(c, r)};
            component.at<int>(r, c) = id;
            while (!stack.empty())
            {
                const cv::Point p = stack.back();
                stack.pop_back();
                componentPixels[id].push_back(p);
                for (const cv::Point & o : offsets)
                {
                    const int nr = p.y + o.y, nc = p.x + o.x;
                    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                    if (clusters_.at<int>(nr, nc) != cluster || component.at<int>(nr, nc) != -1) continue;
                    if (!close(p.y, p.x, nr, nc)) continue;
                    component.at<int>(nr, nc) = id;
                    stack.push_back(cv::Point(nc, nr));
                }
            }
        }
    }

    // Each cluster keeps its largest component.
    std::vector<int> largest(centers_.size(), -1);
    for (size_t id = 0; id < componentPixels.size(); id++)
    {
        int & best = largest[componentCluster[id]];
        if (best == -1 || componentPixels[id].size() > componentPixels[best].size()) best = static_cast<int>(id);
    }

    const double minFragment = params_.connectivity_min_fragment_frac_ * params_.step_ * params_.step_;
    int merged = 0, created = 0, dropped = 0;
    for (size_t id = 0; id < componentPixels.size(); id++)
    {
        if (largest[componentCluster[id]] == static_cast<int>(id)) continue;
        // Count 3D-close edges to each neighboring cluster.
        std::map<int, int> edges;
        for (const cv::Point & p : componentPixels[id])
        {
            for (const cv::Point & o : offsets)
            {
                const int nr = p.y + o.y, nc = p.x + o.x;
                if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
                const int other = clusters_.at<int>(nr, nc);
                if (other == -1 || other == componentCluster[id]) continue;
                if (close(p.y, p.x, nr, nc)) edges[other]++;
            }
        }
        int target = -1;
        if (!edges.empty())
        {
            target = std::max_element(edges.begin(), edges.end(),
                                      [](const auto & a, const auto & b) { return a.second < b.second; })->first;
            merged++;
        }
        else if (componentPixels[id].size() >= minFragment)
        {
            target = static_cast<int>(centers_.size());
            centers_.push_back(std::vector<double>(centers_[componentCluster[id]].size(), 0.0));
            centers_.back()[CENTER_ID] = (double) next_center_id_++;
            center_counts_.push_back(0);
            created++;
        }
        else
        {
            dropped++;
        }
        for (const cv::Point & p : componentPixels[id]) clusters_.at<int>(p.y, p.x) = target;
    }
    RCLCPP_DEBUG_STREAM(node_->get_logger(), "connectivity: " << componentPixels.size() << " components, "
                        << merged << " merged, " << created << " new clusters, " << dropped << " dropped");
}

/* An excluded-label pixel strictly between a and b on the pixel line (Bresenham); integral-image fast path. */
bool SuperpixelDepthSegmenter::lineBlocked(const cv::Point & a, const cv::Point & b) const
{
    const int x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x) + 1, y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y) + 1;
    if (excludedIntegral_.at<int>(y1, x1) - excludedIntegral_.at<int>(y0, x1) - excludedIntegral_.at<int>(y1, x0)
        + excludedIntegral_.at<int>(y0, x0) == 0)
        return false;  // no excluded pixel in the bounding box
    int x = a.x, y = a.y;
    const int dx = std::abs(b.x - a.x), dy = -std::abs(b.y - a.y), sx = a.x < b.x ? 1 : -1, sy = a.y < b.y ? 1 : -1;
    int err = dx + dy;
    while (true)
    {
        const int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x += sx; }
        if (e2 <= dx) { err += dx; y += sy; }
        if (x == b.x && y == b.y)
            return false;
        if (excluded_.at<uint8_t>(y, x))
            return true;
    }
}

/* debug_pixel_counts: real (non-filled) valid pixels currently assigned to a cluster. */
double SuperpixelDepthSegmenter::countRealLabeled() const
{
    if (realMask_.empty())
        return 0.0;
    return static_cast<double>(cv::countNonZero((clusters_ >= 0) & realMask_));
}

void SuperpixelDepthSegmenter::generateSuperpixels(const cv::Mat & depth_image,
                                                    // const cv::Mat & label_image,
                                                    const cv::Mat & normal_image)
{
    // RCLCPP_INFO_STREAM(node_->get_logger(), "   [SuperpixelDepthSegmenter::generateSuperpixels]");

    srand(1);

    cv::Point current;

    float depth;
    // uint8_t label;
    cv::Vec3f normal;

    bool check;
    double dist;


    // Generate superpixels
    const int iterations = warm_frame_ ? params_.warm_iterations_ : params_.num_iterations_;
    for (int i = 0; i < iterations; i++)
    {
        // RCLCPP_INFO_STREAM(node_->get_logger(), "       Iteration: " << i);

        /* Reset distance and cluster values. */
        distances_ = cv::Mat(depth_image.size(), CV_64F, cv::Scalar(std::numeric_limits<double>::max()));
        // clusters_ = cv::Mat(depth_image.size(), CV_32S, cv::Scalar(-1)); // 32-bit signed integer

        /* Update distances and clusters */
        for (size_t j = 0; j < centers_.size(); j++) 
        {
            /* Only compare to pixels in a 2 x step by 2 x step region. */
            for (int r = centers_[j][1] - params_.step_; r < centers_[j][1] + params_.step_; r++) 
            {
                // #pragma omp parallel for
                for (int c = centers_[j][0] - params_.step_; c < centers_[j][0] + params_.step_; c++) 
                {                
                    current = cv::Point(c, r);
                    if (isPixelValid(depth_image, normal_image, current, params_.k_c_, params_.pixel_tilt_check_)) 
                    {
                        depth = depth_image.at<float>(r, c);
                        normal = normal_image.at<cv::Vec3f>(r, c);

                        check = params_.constraint_ ? checkConstraints(j, depth, normal, current) : true;

                        dist = computeDistance(j, 
                                                depth,
                                                normal,
                                                current);

                        if (check && dist < distances_.at<double>(r, c)) 
                        {
                            distances_.at<double>(r, c) = dist;
                            clusters_.at<int>(r, c) = j;
                        }
                    }
                }
            }
        }

        updateCenters(depth_image, normal_image);
    }

    if (params_.debug_pixel_counts_)
        lastCounts_["px_slic"] = countRealLabeled();
    if (params_.connectivity_)
    {
        const auto connectivityBegin = std::chrono::steady_clock::now();
        enforceConnectivity(depth_image);
        updateCenters(depth_image, normal_image);
        lastConnectivityMs_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - connectivityBegin).count();
    }
    if (params_.debug_pixel_counts_)
        lastCounts_["px_connectivity"] = countRealLabeled();

    // RCLCPP_INFO_STREAM(node_->get_logger(), "       centers:");
    // for (int j = 0; j < center_counts_.size(); j++)
    // {
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "           [" << j << "]: ");
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "               pixel: " << centers_[j][0] << ", " << centers_[j][1]);
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "               depth: " << centers_[j][2]);
    //     // RCLCPP_INFO_STREAM(node_->get_logger(), "               label: " << centers_[i][3]);
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "               normal: " << centers_[j][3] << ", " << centers_[j][4] << ", " << centers_[j][5]);
    //     RCLCPP_INFO_STREAM(node_->get_logger(), "               counts: " << center_counts_[j]);
    // }
}

bool SuperpixelDepthSegmenter::checkConstraints(const int & center_idx, 
                                                const float & depth,
                                                // const uint8_t & label,
                                                const cv::Vec3f & normal,
                                                const cv::Point & pixel)
{
    cv::Point center_pixel = cv::Point(centers_[center_idx][0], centers_[center_idx][1]);
    float center_depth = centers_[center_idx][2];
    // uint8_t center_label = centers_[center_idx][3];
    cv::Vec3f center_normal = cv::Vec3f(centers_[center_idx][3], centers_[center_idx][4], centers_[center_idx][5]);

    cv::Vec3f egocanPt;
    pixelToEgocanFrame(egocanPt, pixel, depth, params_);

    cv::Vec3f centerEgocanPt;
    pixelToEgocanFrame(centerEgocanPt, center_pixel, center_depth, params_);

    bool normal_check = !params_.use_normals_ || normal.dot(center_normal) > 0.75;

    bool plane_distance_check = std::abs( (centerEgocanPt - egocanPt).dot(center_normal))  < 0.01;

    return normal_check && plane_distance_check;
}

double SuperpixelDepthSegmenter::computeDistance(const int & center_idx, 
                                                    const float & depth,
                                                    // const uint8_t & label,
                                                    const cv::Vec3f & normal,
                                                    const cv::Point & pixel)
{
    // RCLCPP_INFO_STREAM(node_->get_logger(), "   [SuperpixelDepthSegmenter::computeDistance]");

    cv::Point center_pixel = cv::Point(centers_[center_idx][0], centers_[center_idx][1]);
    float center_depth = centers_[center_idx][2];
    // uint8_t center_label = centers_[center_idx][3];
    cv::Vec3f center_normal = cv::Vec3f(centers_[center_idx][3], centers_[center_idx][4], centers_[center_idx][5]);

    cv::Vec3f egocanPt;
    pixelToEgocanFrame(egocanPt, pixel, depth, params_);

    cv::Vec3f centerEgocanPt;
    pixelToEgocanFrame(centerEgocanPt, center_pixel, center_depth, params_);

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_idx: " << center_idx);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_pixel: (r:" << center_pixel.y << ", c: " << center_pixel.x << ")");
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_world_pt: " << centerEgocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_depth: " << center_depth);
    // // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_label: " << center_label);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_normal: " << center_normal);

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           pixel: (r: " << pixel.y << ", c: " << pixel.x << ")");
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           world_pt: " << egocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           depth: " << depth);
    // // RCLCPP_INFO_STREAM(node_->get_logger(), "           label: " << label);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           normal: " << normal);


    // Normal term
    double d_normal = params_.use_normals_ ? (1.0 - normal.dot(center_normal)) : 0.0;

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           normal: " << normal);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_normal: " << center_normal);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           d_normal: " << d_normal);

    double max_d_normal = 2.0;
    double weighted_d_normal = params_.w_normal_ * (d_normal / max_d_normal);

    // if (d_normal > max_d_normal)
    // {
    //     RCLCPP_WARN_STREAM(node_->get_logger(), "       d_normal exceeds max, d_normal: " << d_normal << ", max_d_normal: " << max_d_normal);
    // }

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           d_normal: " << d_normal);

    // Plane distance term

    double d_plane = std::abs( (egocanPt - centerEgocanPt).dot(center_normal) );

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           egocanPt: " << egocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           centerEgocanPt: " << centerEgocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           d_plane: " << d_plane);
    double max_d_plane = params_.v_fov_;
    double weighted_d_plane = params_.w_plane_dist_ * (d_plane / max_d_plane);

    // if (d_plane > max_d_plane)
    // {
    //     RCLCPP_WARN_STREAM(node_->get_logger(), "       d_plane exceeds max, d_plane: " << d_plane << ", max_d_plane: " << max_d_plane);
    // }

    double d_world = cv::norm(egocanPt - centerEgocanPt);

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           egocanPt: " << egocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           centerEgocanPt: " << centerEgocanPt);
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           d_world: " << d_world);
    double max_d_world = params_.v_fov_;
    double weighted_d_world = params_.w_world_dist_ * (d_world / max_d_world);

    // if (d_world > max_d_world)
    // {
    //     RCLCPP_WARN_STREAM(node_->get_logger(), "       d_world exceeds max, d_world: " << d_world << ", max_d_world: " << max_d_world);
    // }

    // Compactness term
    double d_compact = sqrt(pow(center_pixel.x - pixel.x, 2) + pow(center_pixel.y - pixel.y, 2));

    // RCLCPP_INFO_STREAM(node_->get_logger(), "           center_pixel: (r:" << center_pixel.y << ", c: " << center_pixel.x << ")");
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           pixel: (r: " << pixel.y << ", c: " << pixel.x << ")");
    // RCLCPP_INFO_STREAM(node_->get_logger(), "           d_compact: " << d_compact);

    double max_compact_dist = sqrt(pow(params_.step_, 2) + pow(params_.step_, 2));
    double weighted_d_compact = params_.w_compact_ * (d_compact / max_compact_dist);

    // if (d_compact > max_compact_dist)
    // {
    //     RCLCPP_WARN_STREAM(node_->get_logger(), "       d_compact exceeds max, d_compact: " << d_compact << ", max_compact_dist: " << max_compact_dist);
    // }

    return weighted_d_normal + weighted_d_plane + weighted_d_world + weighted_d_compact;
}

cv::Point SuperpixelDepthSegmenter::findClosestPixel(const int & center_idx,
                                                        const cv::Point & center, 
                                                        const cv::Mat & depth_image,
                                                        // const cv::Mat & label_image,
                                                        const cv::Mat & normal_image)
{
    // RCLCPP_INFO_STREAM(node_->get_logger(), "   [SuperpixelDepthSegmenter::findClosestPixel]");

    cv::Point new_center = center;

    // inefficient
    for (int delta = 1; delta < params_.step_; delta++)
    {
        for (int i = -delta; i <= delta; i++)
        {
            for (int j = -delta; j <= delta; j++)
            {
                cv::Point current(center.x + j, center.y + i);

                if (isPixelValid(depth_image, normal_image, current, params_.k_c_, params_.pixel_tilt_check_) && // label_image, 
                    clusters_.at<int>(current.y, current.x) == center_idx)
                {
                    new_center = current;
                    return new_center;
                }
            }
        }
    }

    return new_center;
}