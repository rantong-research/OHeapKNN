/*
 * This implementation is developed based on the open-source Garnet framework.
 * https://github.com/FudanMPL/Garnet
 *
 * We extend the original system to implement a parallel-path heap-based
 * KNN scheme. This version adopts a level-wise heap update strategy,
 * where multiple active paths are processed simultaneously during
 * heap maintenance.
 *
 * The code includes secure computation protocols, data sharing procedures,
 * and the full execution pipeline for evaluating the OHeapKNN_b scheme.
 *
 * This implementation improves efficiency over the standard sequential
 * heap update by leveraging batched comparisons and parallel path
 * propagation within the heap.
 *
 * Prototype for public test data only. It reuses test DCF material, uses
 * zero square pairs and triples, and reconstructs the prediction at P1.
 */



#include <iostream>
#include <stdexcept>
#include <random>
#include <chrono>
#include <queue>
#include "../Networking/Player.h"
#include "../Tools/ezOptionParser.h"
#include "../Networking/Server.h"
#include "../Tools/octetStream.h"
#include "../Networking/PlayerBuffer.h"
#include "Tools/PointerVector.h"
#include "../Tools/int.h"
#include "../Math/bigint.h"
#include "../Math/Z2k.hpp"
#include "Tools/TimerWithComm.h"
#include "Math/FixedVec.h"
#include "OHeapKNN_dcf.h"
#include <cctype>
#include <memory>
#include <utility>


using namespace std;
void test_Z2();
const int K=64;// Ring size
static_assert(K == oheap_dcf::bits, "DCF and ring widths must agree");
const int k_const = 5;
static_assert(k_const > 0, "k must be positive");

string dataset_name;
string dir;

int playerno;
ez::ezOptionParser opt;
void parse_argv(int argc, const char** argv);
long long call_evaluate_time=0;


// Global variable for accumulating total execution time
std::chrono::duration<double> total_duration(0);

class Sample{
public:
    vector<int> features;
    int label;
    Sample(int n):features(n){};
};

class KNN_party_base
{
public:
    typedef Z2<K> additive_share;
    TimerWithComm timer;
    const int nplayers=2;
    int m_playerno = 0;// Player ID
    int num_features;// Number of features
    int num_train_data; // Number of training samples
    int num_test_data; // Number of test samples
    int num_label; // Number of labels in training set

    Names playerNames; // Garnet keeps a reference for the player lifetime.
    std::unique_ptr<RealTwoPartyPlayer> m_player;
    vector<std::unique_ptr<Sample>> m_sample; // Training dataset
    vector<std::unique_ptr<Sample>> m_test; // Test dataset
    vector<int>m_label_list; // Training dataset label 

    vector< array<additive_share,2> >m_ESD_vec;
    vector<array<additive_share,2>>m_shared_label_list_count_array;
    virtual void run()=0;


    KNN_party_base(int playerNo):m_playerno(playerNo){};// Constructor

    void start_networking(ez::ezOptionParser& opt);// Establish connection
    void read_meta_and_P0_sample_P1_query();
    virtual void compute_ESD_for_one_query(int idx_of_test)=0;
    virtual void top_1(vector<array<Z2<K>,2>>&shares,int size_of_need_select)=0;  // Top-1 algorithm

    Z2<K> secure_compare(Z2<K>x1,Z2<K>x2,bool greater_than=true);// Default: returns 1 if x1 > x2, otherwise 0 (including equality)
    /*
    */
    void label_compute(vector<Z2<K>>&shares_selected_k, vector<array<Z2<K>,2>>&label_list_count_array); 

    void compare_in_vec(vector<Z2<K>>&shares,const vector<int>compare_idx,vector<Z2<K>>&compare_res,bool greater_than); //
    void compare_in_vec(vector<array<Z2<K>,2>>&shares,const vector<int>compare_idx,vector<Z2<K>>&compare_res,bool greater_than);

    Z2<K> reveal_one_num_to(Z2<K> x,int playerID);
    SignedZ2<K> reveal_one_num_to(SignedZ2<K> x,int playerID);

    void additive_share_data_vec(vector<Z2<K>>&shares,vector<Z2<K>>data_vec={});
    void additive_share_data_vec(vector<Z2<K>>&shares);

    /* 
    Vector multiplication under additive secret sharing:
    double_res = false: v1 * v2 -> res
    double_res = true: v1.size() equals res.size(), both equal to 2 * v2.size(); v1[:half] * v2 || v1[half:] * v2 -> res 
     */
    void mul_vector_additive( vector<Z2<K>>v1 , vector<Z2<K>>v2 , vector<Z2<K>>&res , bool double_res);

    /*
    Scalar multiplication under additive secret sharing:
    res = x1 * x2
    */
    void mul_additive(Z2<K>x1,Z2<K>x2,Z2<K>&res);

    /*
    secure sort in vector:
    size: compare_idx_vec must be even. Every two indices form a pair of elements to compare. compare_res stores duplicated comparison results for alignment in multiplication.
    shares: data to be sorted. If shares is a 2D array, sorting is based on the first dimension.
    compare_idx_vec: 
    compare_res:
    */
    // void SS_vec( vector<Z2<K>>&shares,const vector<int>compare_idx_vec,const vector<Z2<K>>compare_res);
    void SS_vec( vector<array<Z2<K>,2>>&shares,const vector<int>compare_idx_vec,const vector<Z2<K>>compare_res);

    /*
        Secure comparison and swap between two elements
    */
    void SS_scalar(vector<Z2<K>>&shares,int first_idx,int second_idx,bool min_then_max=true);
    void SS_scalar(vector<array<Z2<K>,2>>&shares,int first_idx,int second_idx,bool min_then_max=true);

    
    void LabelCompute_test();
    void test_cmp();

};
class KNN_party_OHeapKNN_b:public KNN_party_base
{
public:
    vector<vector<additive_share>>m_train_additive_share_vec;
    vector<vector<additive_share>>m_test_additive_share_vec;
    vector<additive_share> m_train_label_additive_share_vec;

    KNN_party_OHeapKNN_b(int playerNo):KNN_party_base(playerNo){
        std::cout<<"Entering the KNN_party_OHeapKNN_b class:"<<std::endl;
        heap.resize(k_const+1,{Z2<K>(1000000000000000000),Z2<K>(1000000000000000000)});
    }
        vector<array<Z2<K>,2>> heap;
        int heap_size=k_const;
         void swap(array<Z2<K>,2>& a,array<Z2<K>,2>& b){
         a[0]=a[0]^b[0];
         b[0]=b[0]^a[0];
         a[0]=a[0]^b[0];
         a[1]=a[1]^b[1];
         b[1]=b[1]^a[1];
         a[1]=a[1]^b[1];
        }
        void down(int i){
     octetStream os;
     Z2<K> tmp, x1;
    int t = i;
    
    if ((i<<1) <= heap_size) {
    x1 = secure_compare(heap[i<<1][0], heap[i][0], true);
    x1.pack(os);
    m_player->send(os);
    m_player->receive(os);
    tmp.unpack(os);
    os.clear();
    tmp = tmp + x1;
     if(tmp==1)   t <<= 1;
    }

    if ((i<<1)+1 <= heap_size) {
        x1 = secure_compare(heap[(i<<1)+1][0], heap[t][0], true);
        x1.pack(os);
        m_player->send(os);
        m_player->receive(os);
        tmp.unpack(os);
        os.clear();
        tmp = tmp + x1;
       if(tmp==1)   t = (i<<1)+1;
    }
    if (t != i) {
        swap(heap[i], heap[t]);
        down(t);
    }
}
        
    void additive_share_all_data(); 

    void compute_ESD_for_one_query(int idx_of_test);
    void top_1(vector<array<Z2<K>,2>>&shares,int size_of_need_select);
    void run();

    void test_additive_share_all_data_function();

};



int main(int argc, const char** argv)
try
{
    if (argc == 2 && std::string(argv[1]) == "--generate-test-dcf") {
        oheap_dcf::generate();
        oheap_dcf::check_test_material();
        std::cout << "Created test material in " << oheap_dcf::directory << std::endl;
        return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--check-test-dcf") {
        oheap_dcf::check_test_material();
        return 0;
    }
    if (argc < 2)
        throw std::invalid_argument("Provide party 0 or 1, or --generate-test-dcf");
    parse_argv(argc, argv);
    if (playerno != 0 && playerno != 1)
        throw std::invalid_argument("Expected party 0 or 1");
    oheap_dcf::validate(playerno);

    dir = "knn-1/";
    const vector<string> dataset_name_list = {"iris"};
    for (const auto& dataset : dataset_name_list) {
        dataset_name = dataset;
        std::cout << "-----------DataSet:" << dataset_name << "-----------------" << std::endl;
        KNN_party_OHeapKNN_b party(playerno);
        party.start_networking(opt);
        party.run();
    }
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}

void KNN_party_base::start_networking(ez::ezOptionParser& opt)
{
    string hostname, ipFileName;
    int pnbase;
    int my_port;
    opt.get("--portnumbase")->getInt(pnbase);
    opt.get("--hostname")->getString(hostname);
    opt.get("--ip-file-name")->getString(ipFileName);
    ez::OptionGroup* mp_opt = opt.get("--my-port");
    if (mp_opt->isSet)
      mp_opt->getInt(my_port);
    else
      my_port = Names::DEFAULT_PORT;


    if (ipFileName.size() > 0) {
      if (my_port != Names::DEFAULT_PORT)
        throw runtime_error("cannot set port number when using IP file");
      playerNames.init(playerno, pnbase, ipFileName, nplayers);
    } else {
      Server::start_networking(playerNames, playerno, nplayers,
                              hostname, pnbase, my_port);
    }
    m_player.reset(new RealTwoPartyPlayer(playerNames, 1-playerno, 0));
  }



Z2<K> KNN_party_base::reveal_one_num_to(Z2<K> x,int playerID)
{
    octetStream os;
    if(playerno==playerID)
    {
        m_player->receive(os);
        Z2<K>tmp;
        tmp.unpack(os);
        return tmp+x;
    }
    else
    {
        x.pack(os);
        m_player->send(os);
        return x;
    }
}

SignedZ2<K> KNN_party_base::reveal_one_num_to(SignedZ2<K> x,int playerID)
{
    octetStream os;
    if(playerno==playerID)
    {
        m_player->receive(os);
        SignedZ2<K>tmp;
        tmp.unpack(os);
        return tmp+x;
    }
    else
    {
        x.pack(os);
        m_player->send(os);
        return x;
    }
}
struct DistanceIndex{
    Z2<K>dist;
    Z2<K>index;
    DistanceIndex(Z2<K>dist,int index):dist(dist),index(index){}
};

void KNN_party_OHeapKNN_b::run()
{
    read_meta_and_P0_sample_P1_query();
    if (k_const > num_train_data)
        throw std::invalid_argument("k exceeds the number of training records");
    std::cout<<"sample size:"<<num_train_data<<std::endl;
    std::cout<<"test size:"<<num_test_data<<std::endl;
    std::cout<<"Feature size:"<<num_features<<std::endl;
    
    // generate_triples_save_file();// This function must be run independently and cannot be used together with subsequent load_triple.
    // cout<<"\n generate_triples_save_file success!"<<endl;

    additive_share_all_data(); // One round of communication: P0 shares training data, while P1 shares test data
    cout<<std::flush;
    for (int i = 0; i < num_train_data; ++i)
        m_ESD_vec[i][1] = m_train_label_additive_share_vec[i];

    timer.start(m_player->total_comm());

    m_player->VirtualTwoPartyPlayer_Round=0;
    int right_prediction_cnt = 0;
    for (int idx = 0; idx < num_test_data; ++idx) {
        compute_ESD_for_one_query(idx);
        for (int i = 1; i <= k_const; ++i)
            heap[i] = m_ESD_vec[i - 1];
        for (int i = k_const / 2; i > 0; --i)
            down(i);

        // Slot 0 holds the next candidate. For k == n the heap is complete.
        int next = k_const;
        vector<int> active;
        if (next < num_train_data) {
            heap[0] = m_ESD_vec[next++];
            active.push_back(0);
        }

        octetStream os;
        while (!active.empty()) {
            vector<int> descend(k_const + 1, 0);
            vector<int> indices;
            vector<Z2<K>> results;
            // Compare left children first, then right children using the updated parents.
            for (int side : {0, 1}) {
                indices.clear();
                for (int parent : active) {
                    const int child = 2 * parent + side;
                    if (child == 0 || child > k_const)
                        continue;
                    indices.push_back(parent);
                    indices.push_back(child);
                }
                if (indices.empty())
                    continue;

                results.resize(indices.size());
                compare_in_vec(heap, indices, results, false);
                // Each share is duplicated at 2j and 2j+1. Send and open the same slot.
                for (size_t i = 0; i < indices.size(); i += 2)
                    results[i].pack(os);
                m_player->send(os);
                m_player->receive(os);
                for (size_t i = 0; i < indices.size(); i += 2) {
                    Z2<K> peer;
                    peer.unpack(os);
                    if (results[i] + peer == 1) {
                        const int parent = indices[i], child = indices[i + 1];
                        swap(heap[parent], heap[child]);
                        // If both children won, restore the original left child.
                        if (descend[parent] != 0)
                            swap(heap[descend[parent]], heap[child]);
                        descend[parent] = child;
                    }
                }
                os.clear();
            }

            vector<int> pending;
            // A new candidate can start once the root is free.
            if (next < num_train_data && (descend[0] == 0 || k_const == 1)) {
                heap[0] = m_ESD_vec[next++];
                pending.push_back(0);
            }
            for (int parent : active) {
                const int child = descend[parent];
                if (child != 0 && child <= k_const / 2)
                    pending.push_back(child);
            }
            active.swap(pending);
        }

        vector<Z2<K>> shares_selected_k;
        for (int i = 1; i <= k_const; ++i)
            shares_selected_k.emplace_back(heap[i][1]);
        this->label_compute(shares_selected_k, m_shared_label_list_count_array);
        top_1(m_shared_label_list_count_array, k_const);
        Z2<K> predicted_label = reveal_one_num_to(m_shared_label_list_count_array[0][1], 1);
        if (m_playerno && Z2<K>(m_test[idx]->label) == predicted_label)
            ++right_prediction_cnt;
    }

    if(m_playerno==1)std::cout<<"\nPrediction accuracy : "<<double(right_prediction_cnt)/(double)num_test_data<<endl;

    timer.stop(m_player->total_comm());
    cout<<"Total Round count = "<<m_player->VirtualTwoPartyPlayer_Round<< " online round"<<endl;
    std::cout << "Party total time = " << timer.elapsed() << " seconds" << std::endl;
    std::cout << "Party Data sent = " << timer.mb_sent() << " MB"<<std::endl;

    std::cout<<"call_evaluate_nums : "<<call_evaluate_time<<std::endl;

    std::cout << "Total elapsed time in the Evaluation function: " << total_duration.count() << " seconds" << std::endl;
    call_evaluate_time=0;
    total_duration = std::chrono::duration<double>(0);
    std::cout<<"-----------------------------------------------------"<<std::endl;

}


// The protocol implemented in this function follows the SecKNN paper
// and is realized within the Garnet framework.
void KNN_party_base::label_compute(vector<Z2<K>>&share_k_neighbors, vector<array<Z2<K>,2>>&label_list_count_array)
{
    // The voting batch contains k*k ordered comparisons.
    const size_t k = k_const;
    label_list_count_array.resize(k);
    vector<vector<Z2<K>>> cmp_2d_vec_res(k, vector<Z2<K>>(k));
    vector<int> cmp_vec_idx;
    cmp_vec_idx.reserve(2 * k * k);
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j < k; ++j) {
            cmp_vec_idx.emplace_back(i);
            cmp_vec_idx.emplace_back(j);
        }
    }
    vector<Z2<K>>cmp_res_vec(cmp_vec_idx.size());
    compare_in_vec(share_k_neighbors,cmp_vec_idx,cmp_res_vec,true);
    for (size_t i = 0; i < cmp_res_vec.size(); i += 2) {
        cmp_2d_vec_res[cmp_vec_idx[i]][cmp_vec_idx[i + 1]] = Z2<K>(m_playerno) - cmp_res_vec[i];
    }

    vector<Z2<K>> v1(k * k), v2(k * k), res(k * k);
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j < k; ++j) {
            v1[i*k+j]=cmp_2d_vec_res[i][j];
            v2[i*k+j]=cmp_2d_vec_res[j][i];
        }
    }
    mul_vector_additive(v1,v2,res,false);

    for (size_t i = 0; i < k; ++i) {
        Z2<K>tmp(0);
        for (size_t j = 0; j < k; ++j) {
            tmp+=res[i*k+j];
        }
        label_list_count_array[i]={tmp,share_k_neighbors[i]};
    }
    // cout<<"Test result of label_list_count_array (frequency  label):"<<endl;
    // for(int i=0;i<k_const;i++){
    //     Z2<K>tmp_0=reveal_one_num_to(label_list_count_array[i][0],1);//Occurrence frequency
    //     Z2<K>tmp_1=reveal_one_num_to(label_list_count_array[i][1],1);//Corresponding label
    //     if(playerno==1){
    //         std::cout<<tmp_0<<"  "<<tmp_1<<endl;
    //     }
    // }



    // for(int i=0;i<num_label;i++)
    // {
    //     Z2<K>tmp(0);
    //     for(int j=0;j<k_const;j++)
    //     {
    //         // Z2<K>u1=Z2<K>(m_playerno)-this->secure_compare(label_list_count_array[i][1],shares_selected_k[j]);
    //         // Z2<K>u2=Z2<K>(m_playerno)-this->secure_compare(shares_selected_k[j],label_list_count_array[i][1]);
    //         vector<Z2<K>>U(4),value_tmp={label_list_count_array[i][1],shares_selected_k[j],shares_selected_k[j],label_list_count_array[i][1]};
    //         compare_in_vec(value_tmp,{0,1,2,3},U,true);
    //         Z2<K>tmp_res;
    //         mul_additive(Z2<K>(m_playerno)-U[0],Z2<K>(m_playerno)-U[2],tmp_res);//这一步Z2<K>(m_playerno)-很重要,不然都是错误的
    //         tmp+=tmp_res;
    //     }
    //     label_list_count_array[i][0]=tmp;
    // }
    
}

void KNN_party_base::compare_in_vec(vector<Z2<K>>&shares,const vector<int>compare_idx_vec,vector<Z2<K>>&compare_res,bool greater_than)
{
    assert(compare_idx_vec.size()&&compare_idx_vec.size()==compare_res.size());
    const auto alpha_share = oheap_dcf::mask_share(m_playerno);
    const size_t size_res = compare_idx_vec.size() / 2;

    vector<SignedZ2<K>>compare_res_t(compare_res.size());
    if(greater_than)
    {
        for(size_t i=0;i<size_res;i++)
        {
            compare_res_t[i]=SignedZ2<K>(shares[compare_idx_vec[(i<<1)+1]])-SignedZ2<K>(shares[compare_idx_vec[i<<1]])+alpha_share;
            //  cout<<reveal_one_num_to(shares[compare_idx_vec[2*i]],0)<<" "<<reveal_one_num_to(shares[compare_idx_vec[2*i+1]],0)<<endl;
        }
    }
    else{
        for(size_t i=0;i<size_res;i++)
        {
            compare_res_t[i]=SignedZ2<K>(shares[compare_idx_vec[i<<1]])-SignedZ2<K>(shares[compare_idx_vec[(i<<1)+1]])+alpha_share;
            //  cout<<reveal_one_num_to(shares[compare_idx_vec[2*i]],0)<<" "<<reveal_one_num_to(shares[compare_idx_vec[2*i+1]],0)<<endl;
        }
    }

       
    vector<SignedZ2<K>>tmp_res(size_res);

    octetStream send_os,receive_os;
    for(size_t i=0;i<size_res;i++)compare_res_t[i].pack(send_os);
    m_player->send(send_os);
    m_player->receive(receive_os);
    for(size_t i=0;i<size_res;i++)
    {
        SignedZ2<K>ttmp;
        ttmp.unpack(receive_os);
        tmp_res[i]=compare_res_t[i]+ttmp;
    }

    for(size_t i=0;i<size_res;i++)
    {
        compare_res[2*i] = oheap_dcf::comparison_share(tmp_res[i], m_playerno);
        compare_res[2*i+1] = compare_res[2*i];
    }

}




void KNN_party_base::compare_in_vec(vector<array<Z2<K>,2>>&shares,const vector<int>compare_idx_vec,vector<Z2<K>>&compare_res,bool greater_than)
{
    assert(compare_idx_vec.size()&&compare_idx_vec.size()==compare_res.size());
    const auto alpha_share = oheap_dcf::mask_share(m_playerno);
    const size_t size_res = compare_idx_vec.size() / 2;


    vector<SignedZ2<K>>compare_res_t(compare_res.size());
    if(greater_than)
    {
        for(size_t i=0;i<size_res;++i)
        {
            compare_res_t[i]=SignedZ2<K>(shares[compare_idx_vec[(i<<1)+1]][0])-SignedZ2<K>(shares[compare_idx_vec[i<<1]][0])+alpha_share;
            //  cout<<reveal_one_num_to(shares[compare_idx_vec[2*i]],0)<<" "<<reveal_one_num_to(shares[compare_idx_vec[2*i+1]],0)<<endl;
        }
    }
    else{
        for(size_t i=0;i<size_res;++i)
        {
            compare_res_t[i]=SignedZ2<K>(shares[compare_idx_vec[i<<1]][0])-SignedZ2<K>(shares[compare_idx_vec[(i<<1)+1]][0])+alpha_share;
            //  cout<<reveal_one_num_to(shares[compare_idx_vec[2*i]],0)<<" "<<reveal_one_num_to(shares[compare_idx_vec[2*i+1]],0)<<endl;
        }
    }
    
    // cout<<endl;
       
    vector<SignedZ2<K>>tmp_res(size_res);

    octetStream send_os,receive_os;
    for(size_t i=0;i<size_res;++i)compare_res_t[i].pack(send_os);
    m_player->send(send_os);
    m_player->receive(receive_os);
    for(size_t i=0;i<size_res;++i)
    {
        SignedZ2<K>ttmp;
        ttmp.unpack(receive_os);
        tmp_res[i]=compare_res_t[i]+ttmp;
    }

    for(size_t i=0;i<size_res;++i)
    {
        compare_res[2*i] = oheap_dcf::comparison_share(tmp_res[i], m_playerno);
        compare_res[2*i+1] = compare_res[2*i];
    }

}

// The protocol implemented in this function follows the SecKNN paper
// and is realized within the Garnet framework.
void KNN_party_OHeapKNN_b::top_1(vector<array<Z2<K>,2>>&shares,int size_of_need_select)
{
    // Keep the first maximum in shares[0]. SS_scalar(0, i, false) swaps
    // only when shares[0] < shares[i], so equal counts preserve the
    // earlier entry in the input label list.
    for(int i=1;i<size_of_need_select;++i)
        SS_scalar(shares, 0, i, false);
}


void KNN_party_base::SS_scalar(vector<array<Z2<K>,2>>&shares,int first_idx,int second_idx,bool min_then_max)
{
    Z2<K>u=secure_compare(shares[first_idx][0],shares[second_idx][0],min_then_max);
    vector<Z2<K>> Y(4);
    // mul_additive(u,shares[first_idx][0],y1);
    // mul_additive(u,shares[second_idx][0],y2);
    mul_vector_additive({shares[first_idx][0],shares[second_idx][0],shares[first_idx][1],shares[second_idx][1]},{u,u},Y,true);
    shares[first_idx][0]=shares[first_idx][0]-Y[0]+Y[1];
    shares[second_idx][0]=shares[second_idx][0]+Y[0]-Y[1];

    // mul_additive(u,shares[first_idx][1],y1);
    // mul_additive(u,shares[second_idx][1],y2);
    shares[first_idx][1]=shares[first_idx][1]-Y[2]+Y[3];
    shares[second_idx][1]=shares[second_idx][1]+Y[2]-Y[3];
}


void KNN_party_base::SS_scalar(vector<Z2<K>>&shares,int first_idx,int second_idx,bool min_then_max)
{
    Z2<K>u=secure_compare(shares[first_idx],shares[second_idx],min_then_max);
    vector<Z2<K>> Y(2);
    mul_vector_additive({shares[first_idx],shares[second_idx]},{u,u},Y,false);
    shares[first_idx]=shares[first_idx]-Y[0]+Y[1];
    shares[second_idx]=shares[second_idx]+Y[0]-Y[1];

}

// void KNN_party_base::SS_vec( vector<Z2<K>>&shares,const vector<int>compare_idx_vec,const vector<Z2<K>>compare_res)
// {
//     assert(compare_idx_vec.size()&&compare_idx_vec.size()==compare_res.size());
//     int size_of_cur_cmp=compare_idx_vec.size();
//     vector<Z2<K>>tmp_ss;
//     for(int i=0;i<size_of_cur_cmp;i++)tmp_ss.push_back(shares[compare_idx_vec[i]]);
//     vector<Z2<K>>tmp_res(size_of_cur_cmp);
//     mul_vector_additive(tmp_ss,compare_res,tmp_res,false);
//     for(int i=0;i<size_of_cur_cmp/2;i++)
//     {
//         tmp_ss[2*i]=tmp_ss[2*i]-tmp_res[2*i]+tmp_res[2*i+1];
//         tmp_ss[2*i+1]=tmp_ss[2*i+1] + tmp_res[2*i]-tmp_res[2*i+1];
//     }
//     for(int i=0;i<size_of_cur_cmp;i++)shares[compare_idx_vec[i]]=tmp_ss[i];
// }


void KNN_party_base::SS_vec( vector<array<Z2<K>,2>>&shares,const vector<int>compare_idx_vec,const vector<Z2<K>>compare_res)
{
    assert(compare_idx_vec.size()&&compare_idx_vec.size()==compare_res.size());
    const size_t size_of_cur_cmp = compare_idx_vec.size();
    vector<Z2<K>>tmp_ss;
    for(size_t i=0;i<size_of_cur_cmp;++i)tmp_ss.emplace_back(shares[compare_idx_vec[i]][0]);
    for(size_t i=0;i<size_of_cur_cmp;++i)tmp_ss.emplace_back(shares[compare_idx_vec[i]][1]);
    vector<Z2<K>>tmp_res(size_of_cur_cmp<<1);//The first half stores multiplication results for x, and the second half stores multiplication results for labels
    mul_vector_additive(tmp_ss,compare_res,tmp_res,true);
    const size_t h = size_of_cur_cmp / 2;
    for(size_t i=0;i<h;++i)
    {
        tmp_ss[i<<1]=tmp_ss[i<<1]-tmp_res[i<<1]+tmp_res[(i<<1)+1]; //If comparison result is x1 > x2 -> 1, the order becomes [x_min, x_max]
        tmp_ss[(i<<1)+1]=tmp_ss[(i<<1)+1] + tmp_res[i<<1]-tmp_res[(i<<1)+1];
    }
    for(size_t i=0;i<size_of_cur_cmp;++i)shares[compare_idx_vec[i]][0]=tmp_ss[i];
    for(size_t i=0;i<h;++i)//tmp_ss stores values collected from shares according to compare_idx_vec, and tmp_res stores comparison results; both have twice the comparison length
    {
        tmp_ss[(i<<1)+size_of_cur_cmp]=tmp_ss[(i<<1)+size_of_cur_cmp]-tmp_res[(i<<1)+size_of_cur_cmp]+tmp_res[(i<<1)+1+size_of_cur_cmp];
        tmp_ss[(i<<1)+1+size_of_cur_cmp]=tmp_ss[(i<<1)+1+size_of_cur_cmp] + tmp_res[(i<<1)+size_of_cur_cmp]-tmp_res[(i<<1)+1+size_of_cur_cmp];
    }
    for(size_t i=0;i<size_of_cur_cmp;++i)shares[compare_idx_vec[i]][1]=tmp_ss[i+size_of_cur_cmp];
}


void KNN_party_base::mul_additive(Z2<K>x1,Z2<K>x2,Z2<K>&res)
{
    Z2<K>a(0),b(0),c(0);
    octetStream send_os,receive_os;
    (x1-a).pack(send_os);
    (x2-b).pack(send_os);
    m_player->send(send_os);
    m_player->receive(receive_os);
    Z2<K>tmp_e,tmp_f;
    tmp_e.unpack(receive_os);
    tmp_f.unpack(receive_os);

    Z2<K>e=tmp_e+x1-a;
    Z2<K>f=tmp_f+x2-b;
    Z2<K>r=f*a+e*b+c;;
    if(m_player->my_num())
        r=r+e*f;
    res=r;
}

void KNN_party_base::mul_vector_additive( vector<Z2<K>>v1 , vector<Z2<K>>v2 , vector<Z2<K>>&res , bool double_res)
{
    if(double_res)
    {
        assert(v1.size()==v2.size()*2&&v1.size()==res.size());
        Z2<K>a(0),b(0),c(0);
        octetStream send_os,receive_os;
        const size_t half_size = v2.size();
        for(size_t i=0;i<half_size;++i)
        {
            (v1[i]-a).pack(send_os);
            (v2[i]-b).pack(send_os);
        }
        for(size_t i=0;i<half_size;++i)
        {
            (v1[i+half_size]-a).pack(send_os);
            (v2[i]-b).pack(send_os);
        }
        m_player->send(send_os);
        m_player->receive(receive_os);
        vector<Z2<K>>tmp(v1.size()<<1);
        for(size_t i=0;i<half_size;++i)
        {
            tmp[i<<1].unpack(receive_os);
            tmp[(i<<1)+1].unpack(receive_os);
            tmp[i<<1]=tmp[i<<1]+v1[i]-a;
            tmp[(i<<1)+1]= tmp[(i<<1)+1]+v2[i]-b;
        }
        for(size_t i=0;i<half_size;++i)
        {   
            Z2<K>e=tmp[i<<1];
            Z2<K>f=tmp[(i<<1)+1];
            Z2<K>r=f*a+e*b+c;;
            if(m_player->my_num())
                r=r+e*f;
            res[i]=r;
        }

        for(size_t i=0;i<half_size;++i)
        {
            tmp[i<<1].unpack(receive_os);
            tmp[(i<<1)+1].unpack(receive_os);
            tmp[i<<1]=tmp[i<<1]+v1[i+half_size]-a;
            tmp[(i<<1)+1]= tmp[(i<<1)+1]+v2[i]-b;
        }
        for(size_t i=0;i<half_size;++i)
        {   
            Z2<K>e=tmp[i<<1];
            Z2<K>f=tmp[(i<<1)+1];
            Z2<K>r=f*a+e*b+c;;
            if(m_player->my_num())
                r=r+e*f;
            res[i+half_size]=r;
        }


    }
    else{
        assert(v1.size()==v2.size());
        Z2<K>a(0),b(0),c(0);
        octetStream send_os,receive_os;
        for(size_t i=0;i<v1.size();++i)
        {
            (v1[i]-a).pack(send_os);
            (v2[i]-b).pack(send_os);
        }
        m_player->send(send_os);
        m_player->receive(receive_os);
        vector<Z2<K>>tmp(v1.size()<<1);
        for(size_t i=0;i<v1.size();++i)
        {
            tmp[i<<1].unpack(receive_os);
            tmp[(i<<1)+1].unpack(receive_os);
            tmp[i<<1]=tmp[i<<1]+v1[i]-a;
            tmp[(i<<1)+1]= tmp[(i<<1)+1]+v2[i]-b;
        }
        for(size_t i=0;i<v1.size();++i)
        {   
            Z2<K>&e=tmp[i<<1];
            Z2<K>&f=tmp[(i<<1)+1];
            Z2<K>r=f*a+e*b+c;;
            if(m_player->my_num())
                r=r+e*f;
            res[i]=r;
        }
    }
    
}

Z2<K> KNN_party_base::secure_compare(Z2<K>x1,Z2<K>x2,bool greater_than)//x1>x2-->1   x1<x2-->0   x1==x2-->0
{
    // cout<<x1<<" "<<x2<<endl;
    const auto alpha_share = oheap_dcf::mask_share(m_playerno);
    SignedZ2<K>revealed=SignedZ2<K>(x2)-SignedZ2<K>(x1)+alpha_share;
    if(greater_than==false){
        revealed=SignedZ2<K>(x1)-SignedZ2<K>(x2)+alpha_share;
    }
    
    octetStream send_os,receive_os;
    revealed.pack(send_os);
    m_player->send(send_os);
    m_player->receive(receive_os);
    SignedZ2<K>ttmp;
    ttmp.unpack(receive_os);
    revealed+=ttmp;

    return oheap_dcf::comparison_share(revealed, m_playerno);

}
// The protocol implemented in this function follows the SecKNN paper
// and is realized within the Garnet framework.
void KNN_party_OHeapKNN_b::compute_ESD_for_one_query(int idx_of_test)
{
    // cout<<"Enter compute_ESD_for_one_query"<<endl;
     if(int(m_ESD_vec.size())!=num_train_data)
        m_ESD_vec.resize(num_train_data);
    std::vector<Z2<K>> Z(static_cast<size_t>(num_train_data) * num_features, Z2<K>(0));
    Z2<K>r(0),r_square(0),tmp(0);//Initialized to 0 by default

    octetStream send_os,receive_os;
    size_t base = 0;
    for(int i=0;i<num_train_data;++i,base+=num_features)
    {
    std::vector<Z2<K>>& train_row = m_train_additive_share_vec[i];
    std::vector<Z2<K>>& test_row  = m_test_additive_share_vec[idx_of_test];
    for(int j = 0; j < num_features; ++j){
        Z[base + j] = train_row[j] - test_row[j] + r;
        Z[base + j].pack(send_os);
    }
    }
    m_player->send(send_os);

    m_player->receive(receive_os);
    base=0;
    for(int i=0;i<num_train_data;++i,base+=num_features)
    {	
        for(int j(0);j<num_features;++j)
        {
            tmp.unpack(receive_os);
            Z[base + j] =Z[base + j]+  tmp ;
        }
    }
    base=0;
    for(int i=0;i<num_train_data;++i,base+=num_features)
    {
        tmp=Z2<K>(0); 
        for( int j(0);j<num_features;++j)
        {

            tmp=tmp- (Z[base + j]*r<<1) + r_square;
            if(m_playerno)tmp=tmp+Z[base + j]*Z[base + j];
        }
        m_ESD_vec[i][0]=tmp;
    }
    // cout<<"compute_ESD_for_one_query ended!"<<endl;
}


void KNN_party_OHeapKNN_b::test_additive_share_all_data_function()
{
    Z2<K>tmp_0(0);
    for(int i=0;i<10;i++)
    {
        for(int j=0;j<num_features;j++)
        {
            tmp_0=reveal_one_num_to(m_train_additive_share_vec[i][j],0);
            if(m_playerno==0)assert(tmp_0==Z2<K>(m_sample[i]->features[j]));
        }
    }
    std::cout<<std::endl;
    std::cout<<std::endl;

    for(int i=0;i<10;i++)
    {
        for(int j=0;j<num_features;j++)
        {
            tmp_0=reveal_one_num_to(m_test_additive_share_vec[i][j],0);
            if(m_playerno==0)assert(tmp_0==Z2<K>(m_test[i]->features[j]));
        }
    }
    std::cout<<std::endl;
    std::cout<<std::endl;
    for(int i=0;i<num_train_data;i++)
    {
        tmp_0=reveal_one_num_to(m_ESD_vec[i][1],0);
        if(m_playerno==0) assert(tmp_0==Z2<K>(m_sample[i]->label));
    }
    cout<<"test_additive_share_all_data_function() ended!";
    

}


void KNN_party_base::read_meta_and_P0_sample_P1_query()
{
    const std::string root = "Player-Data/Knn-Data/" + dir + dataset_name + "-data/";
    std::ifstream meta(root + "Knn-meta");
    if (!(meta >> num_features >> num_train_data >> num_test_data) ||
        num_features <= 0 || num_train_data <= 0 || num_test_data <= 0)
        throw std::runtime_error("Missing or invalid " + root + "Knn-meta");

    const bool training = m_playerno == 0;
    const int rows = training ? num_train_data : num_test_data;
    auto& samples = training ? m_sample : m_test;
    const std::string x_path = root + (training ? "P0-0-X-Train" : "P1-0-X-Test");
    const std::string y_path = root + (training ? "P0-0-Y-Train" : "P1-0-Y-Test");
    std::ifstream features(x_path), labels(y_path);
    // A smaller Knn-meta may select a prefix of a preprocessed dataset.
    auto read_integer = [](std::istream& in, int& value, const std::string& name) {
        if (!(in >> value) || (!in.eof() && !std::isspace(in.peek())))
            throw std::runtime_error("Missing or invalid integer in " + name);
    };
    for (int i = 0; i < rows; ++i) {
        std::unique_ptr<Sample> sample(new Sample(num_features));
        for (int& value : sample->features)
            read_integer(features, value, x_path);
        read_integer(labels, sample->label, y_path);
        samples.push_back(std::move(sample));
    }
}

void KNN_party_OHeapKNN_b::additive_share_all_data()
{
    m_train_additive_share_vec.resize(num_train_data);
    for(int i=0;i<num_train_data;++i) 
        m_train_additive_share_vec[i].resize(num_features);

    m_test_additive_share_vec.resize(num_test_data);
    for(int i=0;i<num_test_data;++i)
        m_test_additive_share_vec[i].resize(num_features);

    m_train_label_additive_share_vec.resize(num_train_data);
    m_ESD_vec.resize(num_train_data);

    if(playerno==0)
    {
        octetStream os;
        PRNG prng;
        prng.ReSeed();
        Z2<K>random_data;
        for(int i=0;i<num_train_data;++i)
        {
            for(int j=0;j<num_features;++j)
            {   
                
                random_data.randomize(prng);
                m_train_additive_share_vec[i][j]=Z2<K>(m_sample[i]->features[j])-random_data;

                random_data.pack(os);

            }

            random_data.randomize(prng);
            m_train_label_additive_share_vec[i]=Z2<K>(m_sample[i]->label)-random_data;
            random_data.pack(os);

        }
        m_player->send(os);
        // cout<<"Train data additive_share sending ended!"<<endl;

        os.clear();
        m_player->receive(os);
        for(int i=0;i<num_test_data;++i)
        {
            for(int j=0;j<num_features;++j)
            {
                m_test_additive_share_vec[i][j].unpack(os);
            }
        }
        // cout<<"Test data additive_share receiving ended!"<<endl;

    }
    else
    {
        octetStream os;
        PRNG prng;
        prng.ReSeed();
        Z2<K>random_data;

        m_player->receive(os);
        for(int i=0;i<num_train_data;++i)
        {
            for(int j=0;j<num_features;++j)
            {
                m_train_additive_share_vec[i][j].unpack(os);
            }
            m_train_label_additive_share_vec[i].unpack(os);

        }
        cout<<"Train data additive_share receiving ended!"<<endl;

        os.clear();
        for(int i=0;i<num_test_data;++i)
        {
            for(int j=0;j<num_features;++j)
            {   
                random_data.randomize(prng);
                m_test_additive_share_vec[i][j]=Z2<K>(m_test[i]->features[j])-random_data;
                random_data.pack(os);
            }
        }

        m_player->send(os);
        cout<<"Test data additive_share sending ended!"<<endl;

    } 
    
}


void KNN_party_base::additive_share_data_vec(vector<Z2<K>>&shares,vector<Z2<K>>data_vec)
{
    assert(data_vec.size()!=0&& data_vec.size()==shares.size() );
    octetStream os;
    PRNG prng;
    prng.ReSeed();
    for(int i=0;i<(int)data_vec.size();i++)
    {
        shares[i].randomize(prng);
        shares[i].pack(os);
        shares[i] = data_vec[i]-shares[i];
    }
    m_player->send(os);
}

void KNN_party_base::additive_share_data_vec(vector<Z2<K>>&shares)
{
    octetStream os;
    m_player->receive(os);
    int size_of_share=shares.size();
    for(int i=0;i<size_of_share;i++)
        shares[i].unpack(os);
}


void parse_argv(int argc, const char** argv)
{
  opt.add(
          "5000", // Default.
          0, // Required?
          1, // Number of args expected.
          0, // Delimiter if expecting multiple args.
          "Port number base to attempt to start connections from (default: 5000)", // Help description.
          "-pn", // Flag token.
          "--portnumbase" // Flag token.
  );
  opt.add(
          "", // Default.
          0, // Required?
          1, // Number of args expected.
          0, // Delimiter if expecting multiple args.
          "This m_player's number (required if not given before program name)", // Help description.
          "-p", // Flag token.
          "--m_player" // Flag token.
  );
  opt.add(
          "", // Default.
          0, // Required?
          1, // Number of args expected.
          0, // Delimiter if expecting multiple args.
          "Port to listen on (default: port number base + m_player number)", // Help description.
          "-mp", // Flag token.
          "--my-port" // Flag token.
  );
  opt.add(
          "localhost", // Default.
          0, // Required?
          1, // Number of args expected.
          0, // Delimiter if expecting multiple args.
          "Host where Server.x or party 0 is running to coordinate startup "
          "(default: localhost). "
          "Ignored if --ip-file-name is used.", // Help description.
          "-h", // Flag token.
          "--hostname" // Flag token.
  );
  opt.add(
          "", // Default.
          0, // Required?
          1, // Number of args expected.
          0, // Delimiter if expecting multiple args.
          "Filename containing list of party ip addresses. Alternative to --hostname and running Server.x for startup coordination.", // Help description.
          "-ip", // Flag token.
          "--ip-file-name" // Flag token.
  );
    opt.parse(argc, argv);
    if (opt.isSet("-p"))
        opt.get("-p")->getInt(playerno);
    else if (std::string(argv[1]) == "0" || std::string(argv[1]) == "1")
        playerno = argv[1][0] - '0';
    else
        throw std::invalid_argument("Expected party 0 or 1");
}

void KNN_party_base::LabelCompute_test()
{
    vector<Z2<K>>test_k_neighbors={Z2<K>(1),Z2<K>(0),Z2<K>(2),Z2<K>(2),Z2<K>(2)};

    vector<additive_share>share_k_neighbors(5);//k=5

    octetStream os;
    
    if(playerno==0)
    {
        PRNG prng;
        prng.ReSeed();
        for(int i=0;i<(int)test_k_neighbors.size();i++)
        {
            share_k_neighbors[i].randomize(prng);
            share_k_neighbors[i].pack(os);
            share_k_neighbors[i] = test_k_neighbors[i]-share_k_neighbors[i];
        }
        m_player->send(os);
    }else{
        m_player->receive(os);
        for(size_t i=0;i<share_k_neighbors.size();i++){
            share_k_neighbors[i].unpack(os);
        }
    }
    
    for(size_t i=0;i<test_k_neighbors.size();i++){
        Z2<K>tmp=reveal_one_num_to(share_k_neighbors[i],1);
        if(playerno==1){
            std::cout<<tmp<<" == "<<test_k_neighbors[i]<<endl;
        }
    }

    
    vector<vector<Z2<K>>> cmp_2d_vec_res(k_const,vector<Z2<K>>(k_const));
    vector<int>cmp_vec_idx;
    for(int i=0;i<k_const;i++){
        for(int j=0;j<k_const;j++){
            cmp_vec_idx.push_back(i);
            cmp_vec_idx.push_back(j);
        }
    }
    vector<Z2<K>>cmp_res_vec(cmp_vec_idx.size());
    compare_in_vec(share_k_neighbors,cmp_vec_idx,cmp_res_vec,true);
    for(size_t i=0;i<cmp_res_vec.size()/2;i++){
        cmp_2d_vec_res[cmp_vec_idx[i<<1]][cmp_vec_idx[(i<<1)+1]]=Z2<K>(m_playerno)-cmp_res_vec[i<<1];
    }

    vector<Z2<K>>v1(k_const*k_const),v2(k_const*k_const),res(k_const*k_const);
    for(int i=0;i<k_const;i++){
        for(int j=0;j<k_const;j++){
            v1[i*k_const+j]=cmp_2d_vec_res[i][j];
            v2[i*k_const+j]=cmp_2d_vec_res[j][i];
        }
    }
    mul_vector_additive(v1,v2,res,false);

    vector<array<Z2<K>,2>>label_list_count_array(k_const);
    for(int i=0;i<k_const;i++){
        Z2<K>tmp(0);
        for(int j=0;j<k_const;j++){
            tmp+=res[i*k_const+j];
        }
        label_list_count_array[i]={tmp,share_k_neighbors[i]};
    }

    cout<<"Test results:"<<endl;
    for(int i=0;i<k_const;i++){
        Z2<K>tmp_0=reveal_one_num_to(label_list_count_array[i][0],1);//Occurrence frequency
        Z2<K>tmp_1=reveal_one_num_to(label_list_count_array[i][1],1);//Corresponding label
        if(playerno==1){
            std::cout<<tmp_0<<"  "<<tmp_1<<endl;
        }
    }

}


void test_Z2()
{
    long long x=65;
    long long y=999;
    // long long z=18446744073709543838;
    Z2<64>a(x);
    Z2<64>b(y);
    // cin>>b;
    cout<<a<<endl;
    cout<<b<<endl;
     std::vector<Z2<64>> tt(10);
    for (int i = 0; i < 10; i++) tt[i] = Z2<64>(i); // Initialize only 10 elements
    SignedZ2<K>c=a-b;
    cout<<SignedZ2<K>(a)<<endl;
    cout<<c<<endl;

    vector<Z2<K>>tmp1_vec(10);
    vector<Z2<K>>tmp2_vec(10);
    tmp1_vec[0]=Z2<64>(244);
    tmp2_vec[0]=Z2<64>(1);
    tmp1_vec[1]=Z2<64>(0);
    tmp2_vec[1]=Z2<64>(1);
    tmp1_vec[2]=Z2<64>(24);
    tmp2_vec[2]=Z2<64>(24);
    // KNN_party_base Kbase;
    cout<<endl;

}

void KNN_party_base::test_cmp()
{
    vector<Z2<K>>test_vec={Z2<K>(1),Z2<K>(23),Z2<K>(2),Z2<K>(2),Z2<K>(2)};
    vector<additive_share>share_test_k(5);//k=5
    octetStream os;
    if(playerno==0)
    {
        PRNG prng;
        prng.ReSeed();
        for(int i=0;i<(int)share_test_k.size();i++)
        {
            share_test_k[i].randomize(prng);
            share_test_k[i].pack(os);
            share_test_k[i] = test_vec[i]-share_test_k[i];
        }
        m_player->send(os);
    }else{
        m_player->receive(os);
        for(size_t i=0;i<share_test_k.size();i++){
            share_test_k[i].unpack(os);
        }
    }
    
    for(size_t i=0;i<test_vec.size();i++){
        Z2<K>tmp=reveal_one_num_to(share_test_k[i],1);
        if(playerno==1){
            std::cout<<tmp<<" == "<<test_vec[i]<<endl;
        }
    }
    Z2<K>res1=secure_compare(share_test_k[0],share_test_k[1],true);//x1>x2-->1   x1<x2-->0   x1==x2-->0
    Z2<K>res2=secure_compare(share_test_k[1],share_test_k[0],true);//x1>x2-->1   x1<x2-->0   x1==x2-->0
    Z2<K>res3=secure_compare(share_test_k[0],share_test_k[0],true);//x1>x2-->1   x1<x2-->0   x1==x2-->0
    cout<<"Comparison test: return 1 if x1 > x2, else 0"<<endl;
    Z2<K>tmp=reveal_one_num_to(res1,1);
    if(playerno==1){
        std::cout<<tmp<<" == "<<test_vec[0]<<">"<<test_vec[1]<<endl;
    }

    tmp=reveal_one_num_to(res2,1);
    if(playerno==1){
        std::cout<<tmp<<" == "<<test_vec[1]<<">"<<test_vec[0]<<endl;
    }

    tmp=reveal_one_num_to(res3,1);
    if(playerno==1){
        std::cout<<tmp<<" == "<<test_vec[0]<<">"<<test_vec[0]<<endl;
    }
    

}
